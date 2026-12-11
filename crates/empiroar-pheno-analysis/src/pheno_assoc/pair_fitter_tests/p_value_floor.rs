/// A strongly-associated pair over a large cohort, sized to reach the
/// regime that produced the reported `p_unadjusted = 0`. Deterministic.
fn underflow_pair() -> Pair {
    let n = 20_000;
    let predictor: Vec<f64> = (0..n)
        .map(|i| ((i * 7919) % 1000) as f64 / 1000.0)
        .collect();
    let wobble: Vec<f64> = (0..n).map(|i| ((i * 4703) % 997) as f64 / 997.0).collect();
    // Mostly the predictor plus a small deterministic wobble, so the
    // association is strong enough for |t| to underflow the tails.
    let response: Vec<f64> = predictor
        .iter()
        .zip(wobble.iter())
        .map(|(&p, &w)| 0.9 * p + 0.1 * w)
        .collect();
    Pair::linear(predictor, response).with_min_samples(3)
}

/// End-to-end contract for the reporting floor on a result row.
///
/// This is the test that pins the recoverability guarantee: with the floor
/// active, no p-value column is exactly `0`, while `beta`,
/// `standard_error`, and `test_statistic` are *bit-identical* to the
/// unfloored fit. A consumer can therefore always recompute the true
/// p-value from the statistic, which is the whole reason flooring the
/// reported value is safe.
#[test]
fn floored_row_never_reports_zero_p_yet_keeps_estimates_bit_identical() {
    let floor = PValueFloor::default();
    let unfloored = underflow_pair().fit();
    let floored = underflow_pair().with_p_value_floor(floor).fit();

    assert_eq!(unfloored.error_kind, None, "fixture must fit cleanly");
    assert_eq!(floored.error_kind, None);

    // The fixture must actually exercise underflow, or this guards nothing.
    assert_eq!(
        unfloored.p_unadjusted,
        Some(0.0),
        "fixture must underflow p_unadjusted unfloored"
    );

    // Every p-value column is at or above the floor, and none is zero.
    for (name, value) in [
        ("p_value", floored.p_value),
        ("p_unadjusted", floored.p_unadjusted),
        ("p_adjusted", floored.p_adjusted),
    ] {
        let p = value.unwrap_or_else(|| panic!("{name} must be present on a clean fit"));
        assert!(p > 0.0, "{name} must never be reported as exactly 0");
        assert!(
            p >= floor.min_p(),
            "{name} = {p} must be at or above the floor {}",
            floor.min_p()
        );
    }

    // Estimates and statistics are untouched by the floor.
    assert_eq!(
        floored.beta, unfloored.beta,
        "beta must not be perturbed by the p-value floor"
    );
    assert_eq!(floored.standard_error, unfloored.standard_error);
    assert_eq!(
        floored.test_statistic, unfloored.test_statistic,
        "the statistic must stay exact so the true p-value is recoverable"
    );
    assert_eq!(floored.r_unadjusted, unfloored.r_unadjusted);
    assert_eq!(floored.r2_unadjusted, unfloored.r2_unadjusted);
    assert_eq!(floored.r_adjusted, unfloored.r_adjusted);
}

/// The floor must be inert for ordinary pairs: a row whose p-values are all
/// comfortably representable has to be identical with and without it, so
/// enabling the floor by default cannot change existing results.
#[test]
fn floor_is_inert_for_representable_p_values() {
    let predictor = vec![0.4, 1.1, 1.9, 3.2, 3.8, 5.1, 6.0, 6.7];
    let response = vec![1.0, 2.6, 2.9, 4.9, 4.6, 6.4, 7.2, 7.6];

    let unfloored = Pair::linear(predictor.clone(), response.clone()).fit();
    let floored = Pair::linear(predictor, response)
        .with_p_value_floor(PValueFloor::default())
        .fit();

    assert_eq!(unfloored.error_kind, None);
    assert_eq!(floored.p_value, unfloored.p_value);
    assert_eq!(floored.p_unadjusted, unfloored.p_unadjusted);
    assert_eq!(floored.p_adjusted, unfloored.p_adjusted);
    assert_eq!(floored.beta, unfloored.beta);
}

/// A duplicated phenotype — the response is the predictor in different
/// units — is a perfect relationship, and the row must say so in one voice.
///
/// This is the user-visible face of the non-portable exact-fit branch. The
/// regression half compares a collapsed `se` against an absolute
/// `1e-300`: where the cancellation in `sse` happened to be exact it
/// reported `p_value = 1.0` (maximally *in*significant) while the
/// correlation half of the same row reported `r = 1` with `p` at the floor,
/// and where the cancellation left residue it reported `p = 0` instead —
/// the verdict decided by the BLAS backend rather than the data. Both
/// halves now report the limiting p-value.
///
/// The estimate is unaffected: `beta = 2` is the exact slope either way, so
/// this pins the inference, not the point estimate.
#[test]
fn a_duplicated_phenotype_reports_one_verdict_across_the_whole_row() {
    let predictor = vec![5.0, 1.0, 4.0, 2.0, 7.0, 3.0, 6.0, 0.0, 9.0, 8.0];
    let response: Vec<f64> = predictor.iter().map(|&p| 10.0 + 2.0 * p).collect();
    let floor = PValueFloor::default();

    let res = Pair::linear(predictor, response)
        .with_p_value_floor(floor)
        .with_min_samples(3)
        .fit();

    assert_eq!(res.error_kind, None, "an exact fit is not a failure");
    approx::assert_abs_diff_eq!(res.beta.expect("beta"), 2.0, epsilon = 1e-9);

    let p_value = res.p_value.expect("p_value");
    let p_unadjusted = res.p_unadjusted.expect("p_unadjusted");
    assert_eq!(
        p_value, p_unadjusted,
        "the regression and correlation halves of a perfect relationship \
             must not report opposite extremes"
    );
    assert_eq!(
        p_value,
        floor.min_p(),
        "a perfect relationship reports the limiting p-value, floored"
    );
    approx::assert_abs_diff_eq!(res.r_unadjusted.expect("r"), 1.0, epsilon = 1e-12);
    assert_eq!(
        res.test_statistic,
        Some(f64::INFINITY),
        "t diverges as the residual error vanishes"
    );
}

/// A failure row has null p-values. The floor must not materialize them
/// into the floor value, which would turn "no test was run" into "the most
/// significant result possible".
#[test]
fn floor_does_not_populate_p_values_on_a_failure_row() {
    let res = Pair::linear(vec![0.0, 1.0], vec![1.0, 2.0])
        .with_p_value_floor(PValueFloor::default())
        .fit();

    assert_eq!(res.error_kind.as_deref(), Some("insufficient_samples"));
    assert_eq!(res.p_value, None, "a failure row has no p-value to floor");
    assert_eq!(res.p_unadjusted, None);
    assert_eq!(res.p_adjusted, None);
}
