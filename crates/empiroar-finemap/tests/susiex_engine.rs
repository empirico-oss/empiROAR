use empiroar_finemap::susiex::{
    fit, posthoc_ancestry_probabilities, FitStatus, SusiexInputError, SusiexInputs, SusiexParams,
};

fn ar1(p: usize, rho: f64) -> Vec<f32> {
    let mut m = vec![0f32; p * p];
    for i in 0..p {
        for j in 0..p {
            m[i * p + j] = rho.powi((i as i32 - j as i32).abs()) as f32;
        }
    }
    m
}

/// Noise-free standardized effects `beta = R b` and matching two-sided p.
fn sumstats(ld: &[f32], p: usize, effects: &[(usize, f64)], n: u32) -> (Vec<f64>, Vec<f64>) {
    let beta: Vec<f64> = (0..p)
        .map(|i| {
            effects
                .iter()
                .map(|&(j, b)| f64::from(ld[i * p + j]) * b)
                .sum()
        })
        .collect();
    let pval = beta
        .iter()
        .map(|b| {
            let z = (b * f64::from(n).sqrt()).abs();
            two_sided_p(z)
        })
        .collect();
    (beta, pval)
}

fn two_sided_p(z: f64) -> f64 {
    // Abramowitz-Stegun 7.1.26 erfc approximation, adequate for thresholding.
    let x = z / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (poly * (-x * x).exp()).max(1e-300)
}

fn single_ancestry(p: usize, effects: &[(usize, f64)]) -> SusiexInputs {
    let n = 10_000;
    let ld = ar1(p, 0.6);
    let (beta, pval) = sumstats(&ld, p, effects, n);
    SusiexInputs::new(
        vec![ld],
        vec![beta],
        vec![pval],
        vec![vec![true; p]],
        vec![n],
    )
    .unwrap()
}

#[test]
fn single_causal_variant_is_captured_with_high_pip() {
    let inputs = single_ancestry(40, &[(17, 0.08)]);
    let result = fit(&inputs, &SusiexParams::default());
    assert_eq!(result.status, FitStatus::Converged);
    assert_eq!(result.credible_sets.len(), 1);
    let cs = &result.credible_sets[0];
    assert_eq!(cs.variants[cs.max_member], 17);
    assert!(result.pip[17] > 0.95, "pip {}", result.pip[17]);
    assert!(cs.purity >= 0.5);
    assert!(cs.posthoc.is_none());
    let alpha_sum: f64 = cs.alpha.iter().sum();
    assert!((alpha_sum - 1.0).abs() < 1e-12);
}

#[test]
fn two_independent_signals_give_two_sets() {
    let inputs = single_ancestry(60, &[(10, 0.07), (45, -0.06)]);
    let result = fit(&inputs, &SusiexParams::default());
    assert_eq!(result.status, FitStatus::Converged);
    let mut leads: Vec<usize> = result
        .credible_sets
        .iter()
        .map(|cs| cs.variants[cs.max_member])
        .collect();
    leads.sort_unstable();
    assert_eq!(leads, vec![10, 45]);
}

#[test]
fn null_region_yields_no_credible_sets() {
    let p = 30;
    let ld = ar1(p, 0.5);
    let beta: Vec<f64> = (0..p).map(|i| 0.001 * ((i % 7) as f64 - 3.0)).collect();
    let pval = vec![0.5; p];
    let inputs = SusiexInputs::new(
        vec![ld],
        vec![beta],
        vec![pval],
        vec![vec![true; p]],
        vec![5_000],
    )
    .unwrap();
    let result = fit(&inputs, &SusiexParams::default());
    assert_eq!(result.status, FitStatus::Converged);
    assert!(result.credible_sets.is_empty());
    assert!(result.pip.iter().all(|v| *v == 0.0));
}

#[test]
fn second_ancestry_ld_resolves_a_shared_signal() {
    let p = 30;
    let n = 8_000;
    let causal = 12;
    // Ancestry 0: variants 11..=13 in near-perfect LD. Ancestry 1: weak LD.
    let mut ld0 = ar1(p, 0.3);
    for a in 11..=13 {
        for b in 11..=13 {
            if a != b {
                ld0[a * p + b] = 0.98;
            }
        }
    }
    let ld1 = ar1(p, 0.2);
    let (b0, p0) = sumstats(&ld0, p, &[(causal, 0.08)], n);
    let (b1, p1) = sumstats(&ld1, p, &[(causal, 0.08)], n);

    let single = SusiexInputs::new(
        vec![ld0.clone()],
        vec![b0.clone()],
        vec![p0.clone()],
        vec![vec![true; p]],
        vec![n],
    )
    .unwrap();
    let joint = SusiexInputs::new(
        vec![ld0, ld1],
        vec![b0, b1],
        vec![p0, p1],
        vec![vec![true; p]; 2],
        vec![n, n],
    )
    .unwrap();
    let params = SusiexParams::default();
    let alone = fit(&single, &params);
    let both = fit(&joint, &params);
    assert_eq!(both.status, FitStatus::Converged);
    assert_eq!(both.credible_sets.len(), 1);
    let cs = &both.credible_sets[0];
    assert!(cs.variants.len() <= alone.credible_sets[0].variants.len());
    assert!(both.pip[causal] > alone.pip[causal]);
    let posthoc = cs.posthoc.as_ref().unwrap();
    assert!(posthoc.iter().all(|v| *v > 0.99), "{posthoc:?}");
}

#[test]
fn absent_variant_contributes_no_evidence_in_that_ancestry() {
    let p = 20;
    let n = 6_000;
    let ld0 = ar1(p, 0.4);
    let ld1 = ar1(p, 0.4);
    let absent = 5;
    let (b0, p0) = sumstats(&ld0, p, &[(absent, 0.07)], n);
    let (b1, p1) = sumstats(&ld1, p, &[(absent, 0.07)], n);
    let mut present1 = vec![true; p];
    present1[absent] = false;
    let inputs = SusiexInputs::new(
        vec![ld0, ld1],
        vec![b0, b1],
        vec![p0, p1],
        vec![vec![true; p], present1],
        vec![n, n],
    )
    .unwrap();
    assert_eq!(inputs.beta(1)[absent], 0.0);
    assert_eq!(inputs.p_value(1)[absent], 1.0);
    let result = fit(&inputs, &SusiexParams::default());
    let cs = &result.credible_sets[0];
    assert_eq!(cs.variants[cs.max_member], absent);
    assert!(cs.log_bf[1][absent].abs() < 1e-3);
    assert!(cs.log_bf[0][absent] > 10.0);
}

#[test]
fn purity_and_pvalue_filters_drop_sets() {
    let inputs = single_ancestry(40, &[(17, 0.08)]);
    let strict_p = SusiexParams {
        pval_thresh: 1e-300,
        ..SusiexParams::default()
    };
    let result = fit(&inputs, &strict_p);
    assert_eq!(result.status, FitStatus::Converged);
    assert!(result.credible_sets.is_empty());
    assert!(result.pip.iter().all(|v| *v == 0.0));

    let strict_purity = SusiexParams {
        min_purity: 1.01,
        ..SusiexParams::default()
    };
    assert!(fit(&inputs, &strict_purity).credible_sets.is_empty());
}

#[test]
fn mult_step_and_fixed_l_agree_on_a_single_signal() {
    let inputs = single_ancestry(40, &[(17, 0.08)]);
    let fixed = fit(&inputs, &SusiexParams::default());
    let stepped = fit(
        &inputs,
        &SusiexParams {
            mult_step: true,
            ..SusiexParams::default()
        },
    );
    assert_eq!(stepped.status, FitStatus::Converged);
    assert_eq!(stepped.n_sig, 5);
    assert_eq!(stepped.credible_sets.len(), fixed.credible_sets.len());
    assert_eq!(stepped.pip, fixed.pip);
}

#[test]
fn max_iter_without_convergence_reports_no_sets() {
    let inputs = single_ancestry(40, &[(17, 0.08)]);
    let result = fit(
        &inputs,
        &SusiexParams {
            max_iter: 1,
            ..SusiexParams::default()
        },
    );
    assert_eq!(result.status, FitStatus::MaxIterReached);
    assert!(result.credible_sets.is_empty());
}

#[test]
fn posthoc_assigns_effect_to_the_ancestry_with_evidence() {
    let p = 10;
    let mut strong = vec![0.0; p];
    strong[3] = 40.0;
    let flat = vec![-0.5; p];
    let probs = posthoc_ancestry_probabilities(&[strong, flat]);
    assert!(probs[0] > 0.999);
    assert!(probs[1] < 0.5);
}

#[test]
fn posthoc_truncates_the_shift_toward_zero() {
    // K=1, p=1, log_bf = [1.9]. The reference stores the running maximum in an
    // int and truncates toward zero (LOG_SHIFT = 500):
    //   config 0: value 0,   truncated max 0
    //   config 1: value 1.9, truncated max 1, because 1.9 > 0
    // correct = 1 - 500 = -499
    //   w0 = exp(0 - -499) = exp(499)
    //   w1 = exp(1.9 - -499) = exp(500.9)
    // Untruncated, correct = 1.9 - 500 = -498.1, so the weight exponent is 500
    // rather than 500.9. Both of those exp() results overflow f64, so the
    // probabilities cannot be compared; the witness is that the port matches
    // the truncated exponent and not a shift built from 1.9.
    let truncated = 500.9f64.exp() / (499.0f64.exp() + 500.9f64.exp());
    let from_untruncated_shift = 500.0f64.exp() / (499.0f64.exp() + 500.0f64.exp());
    let probs = posthoc_ancestry_probabilities(&[vec![1.9]]);
    assert!((probs[0] - truncated).abs() < 1e-9, "{}", probs[0]);
    assert!(
        (probs[0] - from_untruncated_shift).abs() > 1e-4,
        "{}",
        probs[0]
    );
}

#[test]
fn non_positive_residual_variance_is_diverged() {
    // r_01 = 5 is not a correlation. The first SER places mass on the large
    // effect, and b' R b then exceeds the residual bound so sigma_sq <= 0.
    let p = 3;
    let mut ld = vec![0f32; p * p];
    for i in 0..p {
        ld[i * p + i] = 1.0;
    }
    ld[1] = 5.0;
    ld[p] = 5.0;
    let beta = vec![0.5, 0.0, 0.0];
    let pvals = vec![1e-20; p];
    let inputs = SusiexInputs::new(
        vec![ld],
        vec![beta],
        vec![pvals],
        vec![vec![true; p]],
        vec![10_000],
    )
    .unwrap();
    for max_iter in [1, 2] {
        let result = fit(
            &inputs,
            &SusiexParams {
                max_iter,
                ..SusiexParams::default()
            },
        );
        assert_eq!(result.status, FitStatus::Diverged, "max_iter={max_iter}");
        assert!(result.credible_sets.is_empty(), "max_iter={max_iter}");
    }
}

#[test]
fn zero_signal_ancestry_is_rejected() {
    let p = 5;
    let err = SusiexInputs::new(
        vec![ar1(p, 0.1)],
        vec![vec![0.0; p]],
        vec![vec![1.0; p]],
        vec![vec![true; p]],
        vec![100],
    )
    .unwrap_err();
    assert_eq!(err, SusiexInputError::NoSignal { ancestry: 0 });
}
