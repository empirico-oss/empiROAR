//! Post-hoc per-ancestry activity probabilities of a credible set.
//!
//! Portions of this module are derived from SuSiEx (https://github.com/getian107/SuSiEx).
//! Copyright (c) 2020 Tian Ge.
//! Licensed under the MIT License; see THIRD_PARTY_NOTICES.md at the repository root.

/// Shift applied below the largest configuration log Bayes factor before
/// exponentiating (`LIMT` in the reference).
const LOG_SHIFT: i64 = 500;

/// For one effect with log Bayes factors `log_bf[k][p]`, enumerate the `2^K`
/// configurations of which ancestries carry the effect. A configuration's
/// weight is `sum_j exp(sum_{k in config} log_bf[k][j])`; the result is, per
/// ancestry, the total weight of configurations that include it.
///
/// Requires `1 <= K <= 64`.
pub fn posthoc_ancestry_probabilities(log_bf: &[Vec<f64>]) -> Vec<f64> {
    let k = log_bf.len();
    assert!(
        (1..=64).contains(&k),
        "post-hoc analysis needs 1..=64 ancestries"
    );
    let p = log_bf[0].len();
    let n_config: u128 = 1u128 << k;

    // One scan of configuration `config`: sum the included ancestries into
    // `acc`, and return that vector's largest value. The reference keeps the
    // running maximum in an `int`, so the caller truncates it toward zero.
    let mut acc = vec![0.0; p];
    let scan = |config: u128, acc: &mut [f64]| -> f64 {
        acc.fill(0.0);
        for (anc, pop) in log_bf.iter().enumerate() {
            if config & (1u128 << anc) != 0 {
                for (slot, v) in acc.iter_mut().zip(pop) {
                    *slot += *v;
                }
            }
        }
        let mut top = f64::NEG_INFINITY;
        for v in acc.iter().copied() {
            if v > top {
                top = v;
            }
        }
        top
    };

    let mut max: i64 = scan(0, &mut acc) as i64;
    for config in 1..n_config {
        let top = scan(config, &mut acc);
        if (max as f64) < top {
            max = top as i64;
        }
    }
    // `40.9 as i64` is 40, so a configuration whose largest log Bayes factor is
    // 40.9 contributes 40 here, and `correct` is -460 rather than -459.1.
    let correct = (max - LOG_SHIFT) as f64;

    let mut prob = Vec::with_capacity(n_config as usize);
    let mut sum_prob = 0.0f64;
    for config in 0..n_config {
        scan(config, &mut acc);
        let mut cur = 0.0f64;
        for v in acc.iter().copied() {
            cur += (v - correct).exp();
        }
        prob.push(cur);
        sum_prob += cur;
    }

    let mut pop_prob = vec![0.0; k];
    for (config, weight) in prob.iter().enumerate() {
        for (anc, out) in pop_prob.iter_mut().enumerate() {
            if (config as u128) & (1u128 << anc) != 0 {
                *out += weight / sum_prob;
            }
        }
    }
    pop_prob
}
