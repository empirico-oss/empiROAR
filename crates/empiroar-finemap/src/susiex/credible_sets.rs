//! Credible sets, purity filtering and overall PIPs (`cal_pip`).
//!
//! Portions of this module are derived from SuSiEx (https://github.com/getian107/SuSiEx).
//! Copyright (c) 2020 Tian Ge.
//! Licensed under the MIT License; see THIRD_PARTY_NOTICES.md at the repository root.

use super::inputs::SusiexInputs;
use super::model::SusiexParams;
use super::posthoc::posthoc_ancestry_probabilities;

/// One kept credible set.
#[derive(Debug, Clone, PartialEq)]
pub struct CredibleSet {
    /// Index of the single effect (`0..L`) that produced the set.
    pub effect: usize,
    /// Member variant indices, in decreasing-`alpha` order.
    pub variants: Vec<usize>,
    /// `alpha` of each member (`CS_PIP`), aligned with `variants`.
    pub cs_pip: Vec<f64>,
    /// Max over ancestries of the minimum `|r|` among members.
    pub purity: f64,
    pub min_p_value: f64,
    pub min_p_value_by_ancestry: Vec<f64>,
    /// Position within `variants` of the largest `alpha` (first on ties).
    pub max_member: usize,
    /// Normalized `alpha` of this effect over every variant (`.snp` `PIP(CS)`).
    pub alpha: Vec<f64>,
    /// `[k][p]` log Bayes factors of this effect (`.snp` `LogBF(CS,Pop)`).
    pub log_bf: Vec<Vec<f64>>,
    /// Per-ancestry post-hoc probability that the effect is active there;
    /// `None` for a single ancestry or more than 64.
    pub posthoc: Option<Vec<f64>>,
}

struct Candidate {
    variants: Vec<usize>,
    cs_pip: Vec<f64>,
    purity: f64,
    min_p: f64,
    min_p_by_ancestry: Vec<f64>,
    filtered: bool,
}

/// Build kept credible sets and overall PIPs from a converged fit.
///
/// `alpha` is `[nsig][p]`; `log_bf` is `[nsig][k][p]`.
pub(crate) fn credible_sets(
    inputs: &SusiexInputs,
    params: &SusiexParams,
    alpha: &[f64],
    log_bf: &[f64],
    nsig: usize,
) -> (Vec<CredibleSet>, Vec<f64>) {
    let (p, k) = (inputs.n_variants(), inputs.n_ancestries());
    if alpha.iter().any(|a| a.is_nan()) {
        return (Vec::new(), vec![0.0; p]);
    }

    let mut norm_alpha: Vec<Vec<f64>> = (0..nsig)
        .map(|l| alpha[l * p..(l + 1) * p].to_vec())
        .collect();
    let sum_pip: Vec<f64> = norm_alpha
        .iter()
        .map(|a| {
            let mut s = 0.0;
            for v in a {
                s += *v;
            }
            s
        })
        .collect();

    // The reference sorts one shared array of variants per effect in turn, so
    // each effect's sort starts from the previous effect's order. A stable
    // sort from that same order reproduces its tie handling whenever the
    // reference's unstable sort keeps equal keys in place.
    let mut order: Vec<usize> = (0..p).collect();
    let mut candidates = Vec::with_capacity(nsig);
    for l in 0..nsig {
        let a = &mut norm_alpha[l];
        order.sort_by(|&x, &y| a[y].partial_cmp(&a[x]).expect("alpha is not NaN"));
        for v in a.iter_mut() {
            *v /= sum_pip[l];
        }
        let mut acc = 0.0;
        let (mut variants, mut cs_pip) = (Vec::new(), Vec::new());
        for &j in &order {
            acc += a[j];
            variants.push(j);
            cs_pip.push(a[j]);
            if acc > params.level {
                break;
            }
        }

        let mut abs_corr = vec![1.0f64; k];
        let mut min_p = 1.0f64;
        let mut min_p_by_ancestry = vec![1.0f64; k];
        for anc in 0..k {
            let pvals = inputs.p_value(anc);
            for &x in &variants {
                let row = inputs.ld_row(anc, x);
                for &y in &variants {
                    let d = f64::from(row[y].abs());
                    if abs_corr[anc] > d {
                        abs_corr[anc] = d;
                    }
                }
                let cur = pvals[x];
                if cur < min_p {
                    min_p = cur;
                }
                if cur < min_p_by_ancestry[anc] {
                    min_p_by_ancestry[anc] = cur;
                }
            }
        }
        let mut purity = abs_corr[0];
        for v in &abs_corr[1..] {
            if purity < *v {
                purity = *v;
            }
        }
        let filtered = purity < params.min_purity || min_p > params.pval_thresh;
        candidates.push(Candidate {
            variants,
            cs_pip,
            purity,
            min_p,
            min_p_by_ancestry,
            filtered,
        });
    }
    deduplicate(&mut candidates);

    let mut pip = vec![0.0; p];
    if candidates.iter().any(|c| !c.filtered) {
        for (j, out) in pip.iter_mut().enumerate() {
            let mut keep = 1.0;
            for (l, c) in candidates.iter().enumerate() {
                if !c.filtered {
                    keep *= 1.0 - norm_alpha[l][j];
                }
            }
            *out = 1.0 - keep;
        }
    }

    let kp = k * p;
    let kept = candidates
        .into_iter()
        .enumerate()
        .filter(|(_, c)| !c.filtered && !c.variants.is_empty())
        .map(|(l, c)| {
            let effect_bf = &log_bf[l * kp..(l + 1) * kp];
            let log_bf: Vec<Vec<f64>> = (0..k)
                .map(|anc| effect_bf[anc * p..(anc + 1) * p].to_vec())
                .collect();
            let posthoc = (k > 1 && k <= 64).then(|| posthoc_ancestry_probabilities(&log_bf));
            CredibleSet {
                effect: l,
                max_member: first_argmax(&c.cs_pip),
                variants: c.variants,
                cs_pip: c.cs_pip,
                purity: c.purity,
                min_p_value: c.min_p,
                min_p_value_by_ancestry: c.min_p_by_ancestry,
                alpha: norm_alpha[l].clone(),
                log_bf,
                posthoc,
            }
        })
        .collect();
    (kept, pip)
}

/// Drop a later set whose membership equals an earlier kept set (`unique`).
fn deduplicate(candidates: &mut [Candidate]) {
    let sorted: Vec<Vec<usize>> = candidates
        .iter()
        .map(|c| {
            let mut v = c.variants.clone();
            v.sort_unstable();
            v
        })
        .collect();
    for i in 0..candidates.len() {
        if candidates[i].filtered {
            continue;
        }
        for j in i + 1..candidates.len() {
            if !candidates[j].filtered && sorted[i] == sorted[j] {
                candidates[j].filtered = true;
            }
        }
    }
}

fn first_argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in values.iter().enumerate().skip(1) {
        if *v > values[best] {
            best = i;
        }
    }
    best
}
