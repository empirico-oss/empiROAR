//! SuSiEx iterative Bayesian stepwise selection (IBSS) and fit control.
//!
//! Portions of this module are derived from SuSiEx (https://github.com/getian107/SuSiEx).
//! Copyright (c) 2020 Tian Ge.
//! Licensed under the MIT License; see THIRD_PARTY_NOTICES.md at the repository root.

use std::f64::consts::PI;

use rayon::prelude::*;

use super::credible_sets::{credible_sets, CredibleSet};
use super::inputs::SusiexInputs;

/// Reference defaults: `--n_sig 5 --level 0.95 --min_purity 0.5 --pval_thresh
/// 1e-5 --max_iter 100 --tol 1e-4 --mult-step False`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SusiexParams {
    pub n_sig: usize,
    pub level: f64,
    pub min_purity: f64,
    pub pval_thresh: f64,
    pub max_iter: usize,
    pub tol: f64,
    pub mult_step: bool,
}

impl Default for SusiexParams {
    fn default() -> Self {
        Self {
            n_sig: 5,
            level: 0.95,
            min_purity: 0.5,
            pval_thresh: 1e-5,
            max_iter: 100,
            tol: 1e-4,
            mult_step: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitStatus {
    /// `|ELBO_t - ELBO_{t-1}| < tol`.
    Converged,
    /// The ELBO became NaN.
    Diverged,
    /// `max_iter` iterations without convergence.
    MaxIterReached,
}

impl FitStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::Diverged => "diverged",
            Self::MaxIterReached => "max_iter_reached",
        }
    }
}

/// Result of [`fit`]. Credible sets and PIPs are empty unless the final fit
/// converged (the reference writes `FAIL` instead).
#[derive(Debug, Clone)]
pub struct SusiexFit {
    pub status: FitStatus,
    /// Number of single effects `L` of the final fit.
    pub n_sig: usize,
    /// IBSS iterations of the final fit.
    pub iterations: usize,
    /// Kept credible sets in output (`CS_ID`) order.
    pub credible_sets: Vec<CredibleSet>,
    /// Overall PIP per variant, `1 - prod(1 - alpha_l)` over kept sets.
    pub pip: Vec<f64>,
    pub sigma_sq: Vec<f64>,
    pub elbo: f64,
}

/// Fit SuSiEx on one region.
pub fn fit(inputs: &SusiexInputs, params: &SusiexParams) -> SusiexFit {
    let mut state = State::new(inputs);
    if !params.mult_step {
        let run = state.run(params.n_sig, params.max_iter, params.tol);
        return state.finish(run, params);
    }

    // Mult-step (`susie_sst_xethn`): fit L = 5. Five kept sets set `nsig` to
    // 11 so the loop's decrement restarts at 10; otherwise, and after a
    // non-converged restart, it decrements until a fit converges. `--n-sig`
    // is not read.
    let mut run = state.run(5, params.max_iter, params.tol);
    let mut nsig = 5usize;
    let mut converged = run.status == FitStatus::Converged;
    if converged && state.credible_sets(params).0.len() == 5 {
        nsig = 11;
        converged = false;
    }
    while !converged {
        if nsig == 0 {
            // The reference would call init(-1); with L = 0 the ELBO is
            // constant so this is only reachable when max_iter < 2.
            break;
        }
        nsig -= 1;
        run = state.run(nsig, params.max_iter, params.tol);
        converged = run.status == FitStatus::Converged;
    }
    state.finish(run, params)
}

#[derive(Debug, Clone, Copy)]
struct Run {
    status: FitStatus,
    iterations: usize,
    elbo: f64,
}

/// Engine state, laid out like the reference: per-(ancestry, variant) arrays
/// are ancestry-major (`k * p + j`); per-effect arrays are effect-major.
pub(crate) struct State<'a> {
    inputs: &'a SusiexInputs,
    p: usize,
    k: usize,
    nsig: usize,
    /// `[nsig][p]`
    pub(crate) alpha: Vec<f64>,
    /// `[nsig][k][p]`
    b: Vec<f64>,
    b_sq: Vec<f64>,
    /// `[nsig][k][p]`, log Bayes factor of the last SER of each effect.
    pub(crate) log_bf: Vec<f64>,
    loglik: Vec<f64>,
    pst_loglik: Vec<f64>,
    sigma_sq: Vec<f64>,
    /// `[k][p]`
    bhat: Vec<f64>,
    beta_ll: Vec<f64>,
    beta: Vec<f64>,
    elbo_old: f64,
    first: bool,
}

impl<'a> State<'a> {
    fn new(inputs: &'a SusiexInputs) -> Self {
        let (p, k) = (inputs.n_variants(), inputs.n_ancestries());
        let beta = inputs.beta.iter().flatten().copied().collect();
        Self {
            inputs,
            p,
            k,
            nsig: 0,
            alpha: Vec::new(),
            b: Vec::new(),
            b_sq: Vec::new(),
            log_bf: Vec::new(),
            loglik: Vec::new(),
            pst_loglik: Vec::new(),
            sigma_sq: vec![1.0; k],
            bhat: vec![0.0; k * p],
            beta_ll: vec![0.0; k * p],
            beta,
            elbo_old: f64::NEG_INFINITY,
            first: true,
        }
    }

    fn init(&mut self, nsig: usize) {
        let (p, k) = (self.p, self.k);
        self.nsig = nsig;
        self.alpha = vec![0.0; nsig * p];
        self.b = vec![0.0; nsig * k * p];
        self.b_sq = vec![0.0; nsig * k * p];
        self.log_bf = vec![0.0; nsig * k * p];
        self.loglik = vec![0.0; nsig];
        self.pst_loglik = vec![0.0; nsig];
        self.bhat.iter_mut().for_each(|v| *v = 0.0);
        self.beta_ll.iter_mut().for_each(|v| *v = 0.0);
        self.sigma_sq.iter_mut().for_each(|v| *v = 1.0);
        self.elbo_old = -1e20;
        self.first = true;
    }

    fn run(&mut self, nsig: usize, max_iter: usize, tol: f64) -> Run {
        self.init(nsig);
        let mut run = Run {
            status: FitStatus::MaxIterReached,
            iterations: 0,
            elbo: f64::NAN,
        };
        for it in 1..=max_iter {
            let (step, elbo) = self.iter(tol);
            run.iterations = it;
            run.elbo = elbo;
            if let Some(status) = step {
                run.status = status;
                break;
            }
        }
        run
    }

    fn finish(self, run: Run, params: &SusiexParams) -> SusiexFit {
        let (credible_sets, pip) = if run.status == FitStatus::Converged {
            self.credible_sets(params)
        } else {
            (Vec::new(), vec![0.0; self.p])
        };
        SusiexFit {
            status: run.status,
            n_sig: self.nsig,
            iterations: run.iterations,
            credible_sets,
            pip,
            sigma_sq: self.sigma_sq,
            elbo: run.elbo,
        }
    }

    fn credible_sets(&self, params: &SusiexParams) -> (Vec<CredibleSet>, Vec<f64>) {
        credible_sets(self.inputs, params, &self.alpha, &self.log_bf, self.nsig)
    }

    /// One IBSS sweep. Returns `Some(status)` on convergence or divergence.
    fn iter(&mut self, tol: f64) -> (Option<FitStatus>, f64) {
        let (p, k, nsig) = (self.p, self.k, self.nsig);
        let kp = k * p;
        for l in 0..nsig {
            self.apply_effect(l, -1.0);
            self.ser(l);
            self.apply_effect(l, 1.0);
        }

        let mut b_sq_sum = vec![0.0; k];
        for l in 0..nsig {
            for (a, sum) in b_sq_sum.iter_mut().enumerate() {
                let start = l * kp + a * p;
                for v in &self.b_sq[start..start + p] {
                    *sum += *v;
                }
            }
        }

        let mut erss = vec![0.0; k];
        for a in 0..k {
            let n = f64::from(self.inputs.n_gwas[a]);
            let b = &self.b;
            let b_of = |l: usize| &b[l * kp + a * p..l * kp + (a + 1) * p];
            // bDb[l][j] = R_j . b_l
            let rows: Vec<Vec<f64>> = (0..p)
                .into_par_iter()
                .map(|j| {
                    let ld = self.inputs.ld_row(a, j);
                    (0..nsig).map(|l| dot_f32(ld, b_of(l))).collect()
                })
                .collect();
            let (mut sum_b_beta, mut sum_bdb, mut sum_dig_bdb) = (0.0, 0.0, 0.0);
            for j in 0..nsig {
                let bdb_j: Vec<f64> = rows.iter().map(|r| r[j]).collect();
                for l in 0..nsig {
                    let prd = dot_f64(&bdb_j, b_of(l));
                    if j == l {
                        sum_dig_bdb += prd;
                    }
                    sum_bdb += prd;
                }
            }
            let beta = &self.beta[a * p..(a + 1) * p];
            for l in 0..nsig {
                sum_b_beta += dot_f64(b_of(l), beta);
            }
            erss[a] = n - 2.0 * n * sum_b_beta + n * sum_bdb - n * sum_dig_bdb + n * b_sq_sum[a];
            self.sigma_sq[a] = 1.0 / n * erss[a];
        }
        // Non-positive residual variance is a reference FAIL. Report it before
        // the first-iteration return so max_iter = 1 is Diverged.
        if self.sigma_sq.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return (Some(FitStatus::Diverged), f64::NAN);
        }

        let mut elbo_new = 0.0;
        for l in 0..nsig {
            elbo_new += self.loglik[l] - self.pst_loglik[l];
        }
        for ((n, sigma_sq), erss) in self.inputs.n_gwas.iter().zip(&self.sigma_sq).zip(&erss) {
            let n = f64::from(*n);
            elbo_new =
                elbo_new - 0.5 * n * (2.0 * PI * sigma_sq).ln() - 1.0 / (2.0 * sigma_sq) * erss;
        }

        if self.first {
            self.first = false;
            self.elbo_old = elbo_new;
            return (None, elbo_new);
        }
        if elbo_new.is_nan() {
            (Some(FitStatus::Diverged), elbo_new)
        } else if (elbo_new - self.elbo_old).abs() < tol {
            (Some(FitStatus::Converged), elbo_new)
        } else {
            self.elbo_old = elbo_new;
            (None, elbo_new)
        }
    }

    /// `bhat += sign * R_k b_l` for every ancestry; on removal also refresh
    /// the residual `beta_ll = beta - bhat`.
    fn apply_effect(&mut self, l: usize, sign: f64) {
        let (p, kp) = (self.p, self.k * self.p);
        let inputs = self.inputs;
        let b = &self.b[l * kp..(l + 1) * kp];
        let beta = &self.beta;
        let remove = sign < 0.0;
        self.bhat
            .par_iter_mut()
            .zip(self.beta_ll.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (bhat, beta_ll))| {
                let (a, j) = (idx / p, idx % p);
                let fit = dot_f32(inputs.ld_row(a, j), &b[a * p..(a + 1) * p]);
                if remove {
                    *bhat -= fit;
                    *beta_ll = beta[idx] - *bhat;
                } else {
                    *bhat += fit;
                }
            });
    }

    /// Multi-ancestry single-effect regression for effect `l`.
    fn ser(&mut self, l: usize) {
        let (p, k) = (self.p, self.k);
        let kp = k * p;
        let inputs = self.inputs;
        let log_bf = &mut self.log_bf[l * kp..(l + 1) * kp];
        let mut mu = vec![0.0; kp];
        let mut mu_sq = vec![0.0; kp];
        for idx in 0..kp {
            let (a, j) = (idx / p, idx % p);
            let n = f64::from(inputs.n_gwas[a]);
            let tau = inputs.tau_sq[a];
            let v_sq = if inputs.present[a][j] {
                self.sigma_sq[a] / n
            } else {
                1e6
            };
            let beta_ll = self.beta_ll[idx];
            let z = beta_ll / v_sq.sqrt();
            log_bf[idx] = 0.5 * (v_sq / (v_sq + tau)).ln() + 0.5 * z * z * tau / (v_sq + tau);
            let phi_sq = 1.0 / (1.0 / v_sq + 1.0 / tau);
            mu[idx] = phi_sq / v_sq * beta_ll;
            mu_sq[idx] = phi_sq + mu[idx] * mu[idx];
        }

        let mut w = vec![0.0; p];
        for a in 0..k {
            for j in 0..p {
                w[j] += log_bf[a * p + j];
            }
        }
        let mut sum_max_bf = 0.0;
        for a in 0..k {
            let pop = &log_bf[a * p..(a + 1) * p];
            let mut max = pop[0];
            for v in pop {
                if max < *v {
                    max = *v;
                }
            }
            sum_max_bf += max;
        }
        let factor = 1.0 / p as f64;
        for v in w.iter_mut() {
            *v = factor * (*v - sum_max_bf).exp();
        }
        let mut sum_w = 0.0;
        for v in &w {
            sum_w += *v;
        }

        let alpha = &mut self.alpha[l * p..(l + 1) * p];
        for j in 0..p {
            alpha[j] = w[j] / sum_w;
        }
        let b = &mut self.b[l * kp..(l + 1) * kp];
        let b_sq = &mut self.b_sq[l * kp..(l + 1) * kp];
        let mut b_sq_sum = vec![0.0; k];
        for idx in 0..kp {
            let j = idx % p;
            b[idx] = alpha[j] * mu[idx];
            b_sq[idx] = alpha[j] * mu_sq[idx];
        }
        for idx in 0..kp {
            b_sq_sum[idx / p] += b_sq[idx];
        }

        let mut loglik = sum_max_bf + sum_w.ln();
        let mut pst_loglik = 0.0;
        for a in 0..k {
            let n = f64::from(inputs.n_gwas[a]);
            let sigma_sq = self.sigma_sq[a];
            let log_norm = 0.5 * n * (2.0 * PI * sigma_sq).ln();
            loglik = loglik - log_norm - 1.0 / (2.0 * sigma_sq) * n;
            let b_beta = dot_f64(&b[a * p..(a + 1) * p], &self.beta_ll[a * p..(a + 1) * p]);
            pst_loglik = pst_loglik
                - log_norm
                - 1.0 / (2.0 * sigma_sq) * (n - 2.0 * n * b_beta + n * b_sq_sum[a]);
        }
        self.loglik[l] = loglik;
        self.pst_loglik[l] = pst_loglik;
    }
}

/// Sequential `f64` dot product over `f32` LD, matching the reference `dotSum`.
#[inline]
fn dot_f32(a: &[f32], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (x, y) in a.iter().zip(b) {
        sum += f64::from(*x) * *y;
    }
    sum
}

#[inline]
pub(crate) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (x, y) in a.iter().zip(b) {
        sum += *x * *y;
    }
    sum
}
