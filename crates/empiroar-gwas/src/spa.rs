//! Saddlepoint (SPA) tail probability for the binary score statistic.
//!
//! The cumulant generating function is the fast-SPA split of Dey et al.
//! (2017, SPAtest "fastSPA"): exact Bernoulli terms over carriers plus a
//! Gaussian term for non-carriers. SAIGE (Zhou et al. 2018) and REGENIE
//! (Mbatchou et al. 2021) also implement it. The one-sided tail is the
//! Barndorff-Nielsen (1990) `r*` form `Phi(w + ln(v / w) / w)`. The two
//! one-sided tails at `-|T|` are summed for the two-sided p. Headline SPA
//! effects are checked against observed REGENIE v4.1 output in
//! `tests/spa_effect_oracle.rs`. The published methods are cited in
//! `docs/references.md`.
//!
//! Portions of this module are derived from REGENIE (https://github.com/rgcgithub/regenie).
//! Copyright (c) 2020-2021 Joelle Mbatchou, Andrey Ziyatdinov & Jonathan Marchini.
//! Licensed under the MIT License; see THIRD_PARTY_NOTICES.md at the repository root.

use std::fmt;

pub(crate) const MAX_EXP_LIM: f64 = 708.0;
/// Root-finder stopping tolerance on `|K'(t) - s|`. The value was introduced
/// with the SPA path without a recorded derivation; it is not
/// `f64::EPSILON.powf(0.25)` (about 1.22e-4).
const DEFAULT_TOL: f64 = 1.051_671_362_148_009_8e-4;

/// Maximum fraction of the distance to the score-statistic support boundary at
/// which the saddlepoint correction is still attempted.
///
/// REGENIE does not apply an analogous mid-range ratio guard; it only requires
/// the score to lie strictly inside the solvability interval `(lim_low, lim_high)`.
/// Empiroar keeps a very loose guard near the boundary for numerical stability.
///
/// Calibration: SPA oracle fixtures sit at `r <= 0.12`; production-like
/// near-separated cases that REGENIE still corrects sit at `r ≈ 0.89–0.90`.
/// The prior threshold `0.5` rejected those REGENIE-valid corrections.
pub(crate) const SPA_MAX_SEPARATION_FRACTION: f64 = 0.99;

/// Score-statistic support for the solvability interval.
///
/// Production `gmod` is the two support sums
/// `[positive residual sum, negative residual sum]`, not a per-sample
/// residual vector. Unit tests in this file that put a per-sample residual
/// vector in `gmod` are exercising [`solvability_bounds`], which sums the
/// vector. Copying that shape into the production assembly double-counts
/// support.
pub struct SpaBoundsInput {
    pub gmod: Vec<f64>,
    pub val_c: f64,
    pub val_a: f64,
}

/// Carrier-only payload for the SPA fast path.
///
/// All per-carrier vectors are precomputed once in [`FastSpaCarriers::from_carriers`]
/// so the K, K', K'' inner loops are pure load + multiply + add + exp/ln work, with
/// no per-iteration divisions, `ln(mu)` calls, or `1 - mu` recomputation. The
/// scalar `val_d_div_val_c` and `non_carrier_inv_val_c_sq_val_b` hold the
/// carrier-centering linear and non-carrier quadratic coefficients that the
/// K-functions add after the carrier reduction.
///
/// All vectors have the same length `n_carriers`.
pub struct FastSpaCarriers {
    /// `c_i = gmod_i / val_c`. The Newton iteration evaluates K, K', K'' at
    /// arguments of the form `t * c_i`; precomputing avoids a division per
    /// term per K evaluation (~50 evaluations × ~1500 terms per variant).
    pub c: Vec<f64>,
    /// Null-fit per-carrier probability `mu_i = phat_i`, clamped into the
    /// open interval (1e-15, 1 - 1e-15) by the caller. Read on every K1/K2
    /// inner iteration to form the denominator `(1 - mu) + mu * exp(t*c)`.
    pub mu: Vec<f64>,
    /// `1 - mu_i`, precomputed so the K1/K2 denominator is one load + FMA.
    pub one_minus_mu: Vec<f64>,
    /// `c_i * mu_i` -- the K1 term's numerator factor.
    pub c_mu: Vec<f64>,
    /// `c_i^2 * mu_i * (1 - mu_i)` -- the K2 term's numerator factor. Fused
    /// so each K2 inner iteration is one load + one FMA in the numerator.
    pub c_sq_mu_one_minus_mu: Vec<f64>,
    /// `ln(mu_i)` -- log-sum-exp constant in K's per-carrier term.
    pub log_mu: Vec<f64>,
    /// `ln(1 - mu_i)` -- log-sum-exp constant in K's per-carrier term.
    pub log_one_minus_mu: Vec<f64>,
    /// `val_d / val_c` -- carrier centering used in K and K'.
    pub val_d_div_val_c: f64,
    /// `val_b / val_c^2` -- non-carrier quadratic coefficient used in K, K',
    /// K''. Precomputed so the per-call non-carrier branch never divides.
    pub non_carrier_inv_val_c_sq_val_b: f64,
}

impl FastSpaCarriers {
    /// Build a `FastSpaCarriers` from raw per-carrier `gmod` and `phat` slices
    /// plus the scalar `val_b`, `val_d`, `val_c`. The function precomputes
    /// every per-carrier quantity used by the SPA fast path so the K, K',
    /// K'' inner loops are free of divisions and `ln` calls.
    ///
    /// Inputs are borrowed (slices) rather than consumed so the caller may
    /// keep its `gmod`/`phat` allocations in a reusable per-thread scratch.
    pub fn from_carriers(gmod: &[f64], phat: &[f64], val_b: f64, val_d: f64, val_c: f64) -> Self {
        let n = gmod.len();
        assert_eq!(
            phat.len(),
            n,
            "gmod and phat must have the same carrier length"
        );
        let inv_val_c = if val_c != 0.0 { 1.0 / val_c } else { 0.0 };
        let val_c_sq = if val_c != 0.0 { val_c * val_c } else { 1.0 };

        let mut c = Vec::with_capacity(n);
        let mut mu_out = Vec::with_capacity(n);
        let mut one_minus_mu = Vec::with_capacity(n);
        let mut c_mu = Vec::with_capacity(n);
        let mut c_sq_mu_one_minus_mu = Vec::with_capacity(n);
        let mut log_mu = Vec::with_capacity(n);
        let mut log_one_minus_mu = Vec::with_capacity(n);

        for i in 0..n {
            let g = gmod[i];
            let m = phat[i];
            let ci = g * inv_val_c;
            let omm = 1.0 - m;
            c.push(ci);
            mu_out.push(m);
            one_minus_mu.push(omm);
            c_mu.push(ci * m);
            c_sq_mu_one_minus_mu.push(ci * ci * m * omm);
            // Caller is responsible for clamping `mu` into (1e-15, 1-1e-15);
            // outside that range these logs would return -inf/NaN and the
            // K-term short-circuit branches below handle the degenerate case.
            log_mu.push(m.ln());
            log_one_minus_mu.push(omm.ln());
        }

        Self {
            c,
            mu: mu_out,
            one_minus_mu,
            c_mu,
            c_sq_mu_one_minus_mu,
            log_mu,
            log_one_minus_mu,
            val_d_div_val_c: val_d * inv_val_c,
            non_carrier_inv_val_c_sq_val_b: val_b / val_c_sq,
        }
    }
}

pub struct SpaConfig {
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for SpaConfig {
    fn default() -> Self {
        Self {
            tol: DEFAULT_TOL,
            max_iter: 1000,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum SpaFailure {
    SolvabilityBoundViolation,
    QuasiCompleteSeparation,
    RootFindingNonConvergence,
    ZeroSecondDerivative,
    /// The two-sided log p is `NaN` or has no finite tail, or the two tails
    /// sum above 1. A tail below the f64 range is not a failure.
    InvalidPvalue,
}

impl fmt::Display for SpaFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpaFailure::SolvabilityBoundViolation => write!(f, "SPA solvability bound violation"),
            SpaFailure::QuasiCompleteSeparation => write!(f, "SPA quasi-complete separation"),
            SpaFailure::RootFindingNonConvergence => write!(f, "SPA root finding non-convergence"),
            SpaFailure::ZeroSecondDerivative => write!(f, "SPA zero second derivative"),
            SpaFailure::InvalidPvalue => write!(f, "SPA invalid p-value"),
        }
    }
}

/// `p_value` is `max(p, P_FLOOR)`. `chi_square` is the 1-df chi-square whose
/// survival function is the unfloored p, so `-log10 p` stays recoverable from
/// it below the floor. Both derive from one log p in [`SpaResult::from_ln_p`].
#[derive(Debug, PartialEq)]
pub struct SpaResult {
    p_value: f64,
    chi_square: f64,
}

impl SpaResult {
    /// A `NaN` log p, or one with no finite tail, is
    /// [`SpaFailure::InvalidPvalue`].
    pub(crate) fn from_ln_p(ln_p: f64) -> Result<Self, SpaFailure> {
        if !ln_p.is_finite() {
            return Err(SpaFailure::InvalidPvalue);
        }
        Ok(Self {
            p_value: ln_p.exp().max(crate::stats::P_FLOOR),
            chi_square: empiroar_regression::chi2_1df_from_ln_sf(ln_p),
        })
    }

    pub(crate) fn p_value(&self) -> f64 {
        self.p_value
    }

    pub(crate) fn chi_square(&self) -> f64 {
        self.chi_square
    }
}

/// `information` is accepted for call-site compatibility and is not used.
/// The solvability interval comes from `input`.
pub fn run_spa(
    score_stat: f64,
    _information: f64,
    input: &SpaBoundsInput,
    fast: &FastSpaCarriers,
    config: &SpaConfig,
) -> Result<SpaResult, SpaFailure> {
    let (lim_low, lim_high) = solvability_bounds(input);
    let u = score_stat;

    if u <= lim_low || u >= lim_high {
        return Err(SpaFailure::SolvabilityBoundViolation);
    }

    // Near-boundary guard (REGENIE has no mid-range analogue; see
    // `SPA_MAX_SEPARATION_FRACTION`).
    let separation_ratio = score_separation_ratio(u, lim_low, lim_high);
    if separation_ratio >= SPA_MAX_SEPARATION_FRACTION {
        return Err(SpaFailure::QuasiCompleteSeparation);
    }

    finish_spa_from_interior(u, input.val_c, fast, config)
}

/// The two-sided SPA p, worked in log space so a tail below the f64 range
/// stays a valid correction.
fn finish_spa_from_interior(
    score_u: f64,
    val_c: f64,
    fast: &FastSpaCarriers,
    config: &SpaConfig,
) -> Result<SpaResult, SpaFailure> {
    SpaResult::from_ln_p(regenie_two_sided_ln_pvalue(score_u, val_c, fast, config)?)
}

/// Fraction of the distance from zero to the score-statistic support boundary.
#[inline]
fn score_separation_ratio(u: f64, lim_low: f64, lim_high: f64) -> f64 {
    let bound = if u >= 0.0 { lim_high } else { lim_low };
    if bound != 0.0 {
        (u / bound).abs()
    } else {
        0.0
    }
}

fn solvability_bounds(input: &SpaBoundsInput) -> (f64, f64) {
    let mut lim_low = 0.0_f64;
    let mut lim_high = 0.0_f64;
    for i in 0..input.gmod.len() {
        let g = input.gmod[i];
        if g < 0.0 {
            lim_low += g;
        } else {
            lim_high += g;
        }
    }
    lim_low -= input.val_a;
    lim_high -= input.val_a;
    (lim_low, lim_high)
}

#[inline]
fn log_one_minus_mu_plus_mu_exp_precomputed(
    mu: f64,
    one_minus_mu: f64,
    log_mu: f64,
    log_one_minus_mu: f64,
    t_c: f64,
) -> f64 {
    // Standard 2-term log-sum-exp closed form:
    //   log(exp(a) + exp(b)) = max(a, b) + log1p(exp(-|a - b|))
    //
    // For our case `a = log(1 - mu)` and `b = log(mu) + t_c`, this
    // computes `log((1 - mu) + mu * exp(t_c))` with one `exp` and one
    // `ln_1p` per call, vs a formulation with two `exp` and one
    // `ln`. `ln_1p` is accurate near zero, which is exactly the regime
    // `exp(-|a - b|)` lives in.
    if mu < 1e-15 {
        return 0.0;
    }
    if one_minus_mu < 1e-15 {
        return t_c;
    }
    let a = log_one_minus_mu;
    let b = log_mu + t_c;
    if a >= b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

fn compute_k_fast(t: f64, fast: &FastSpaCarriers) -> f64 {
    // Fast CGF approximation: exact log term for carriers + quadratic
    // approximation for non-carriers.
    //
    // The carrier log already carries its implicit linear (derivative at 0
    // = sum_carrier(c_i * mu_i) = val_d/val_c). To get K'(0) = 0 we subtract
    // only the carrier centering `t * val_d/val_c`, NOT the full
    // `t * val_a/val_c`.
    //
    // The non-carrier term `0.5 * t^2 * val_b / val_c^2` is the second-order
    // expansion of the *centered* non-carrier CGF
    // `sum_nc [ln(1 - mu_i + mu_i e^{t c_i}) - t c_i mu_i]`, whose linear
    // term is exactly zero, so it needs no centering subtraction. `val_b` is
    // the non-carrier variance (V minus the carrier part, by subtraction).
    // The truncation error starts at the
    // third cumulant, which is small because non-carrier |c_i| (the
    // covariate residual) is small for a rare allele.
    let c = fast.c.as_slice();
    let mu = fast.mu.as_slice();
    let one_minus_mu = fast.one_minus_mu.as_slice();
    let log_mu = fast.log_mu.as_slice();
    let log_one_minus_mu = fast.log_one_minus_mu.as_slice();
    let n_carriers = c.len();
    let mut sum = 0.0;
    for i in 0..n_carriers {
        sum += log_one_minus_mu_plus_mu_exp_precomputed(
            mu[i],
            one_minus_mu[i],
            log_mu[i],
            log_one_minus_mu[i],
            t * c[i],
        );
    }
    let non_carrier_k = 0.5 * t * t * fast.non_carrier_inv_val_c_sq_val_b;
    sum + non_carrier_k - t * fast.val_d_div_val_c
}

#[inline]
fn k2_term_precomputed(mu: f64, one_minus_mu: f64, c_sq_mu_one_minus_mu: f64, t_c: f64) -> f64 {
    if mu < 1e-15 || one_minus_mu < 1e-15 {
        return 0.0;
    }
    let z = t_c.clamp(-MAX_EXP_LIM, MAX_EXP_LIM);
    let exp_z = z.exp();
    let denom = one_minus_mu + mu * exp_z;
    c_sq_mu_one_minus_mu * exp_z / (denom * denom)
}

fn compute_k2_fast(t: f64, fast: &FastSpaCarriers) -> f64 {
    let c = fast.c.as_slice();
    let mu = fast.mu.as_slice();
    let one_minus_mu = fast.one_minus_mu.as_slice();
    let c_sq_mu_one_minus_mu = fast.c_sq_mu_one_minus_mu.as_slice();
    let n_carriers = c.len();
    let mut sum = 0.0;
    for i in 0..n_carriers {
        sum += k2_term_precomputed(mu[i], one_minus_mu[i], c_sq_mu_one_minus_mu[i], t * c[i]);
    }
    let non_carrier_k2 = fast.non_carrier_inv_val_c_sq_val_b;
    sum + non_carrier_k2
}

/// Per-carrier fused K' and K'' contribution. Shares `exp(t_c)` and the
/// denominator `(1 - mu) + mu * exp(t_c)` between the two terms, so one
/// fused inner iteration costs one `exp` instead of two.
///
/// Returns `(k1_term, k2_term)` for one carrier at `t_c`, sharing one `exp(t_c)`
/// and one denominator with the scalar K'' term at the same `t_c`.
#[inline]
pub(crate) fn k1k2_term_precomputed(
    mu: f64,
    one_minus_mu: f64,
    c: f64,
    c_mu: f64,
    c_sq_mu_one_minus_mu: f64,
    t_c: f64,
) -> (f64, f64) {
    if mu < 1e-15 {
        return (0.0, 0.0);
    }
    if one_minus_mu < 1e-15 {
        // K1 -> c, K2 -> 0 (denominator → mu * exp_z dominates and
        // mu * (1 - mu) → 0, matching the standalone helpers).
        return (c, 0.0);
    }
    let z = t_c.clamp(-MAX_EXP_LIM, MAX_EXP_LIM);
    let exp_z = z.exp();
    let denom = one_minus_mu + mu * exp_z;
    let k1_val = c_mu * exp_z / denom;
    let k2_val = c_sq_mu_one_minus_mu * exp_z / (denom * denom);
    (k1_val, k2_val)
}

/// Carrier-only fused K' / K'' evaluation used by the REGENIE SPA root finder.
///
/// For `n_carriers >= 16`, [`crate::spa_simd::compute_k1k2_carriers_simd`]
/// evaluates four carriers per iteration; smaller counts use the scalar fused helper.
fn compute_k1k2_fast(t: f64, fast: &FastSpaCarriers) -> (f64, f64) {
    let n_carriers = fast.c.len();
    // SIMD dispatch: above ~16 carriers the cost of the 4-wide kernel's
    // setup is amortised by the inner loop savings on x86 (AVX2 = 4-wide
    // f64). On aarch64-apple-darwin NEON is 2-wide and Apple's libm
    // `exp` is highly tuned, so the SIMD and scalar paths run at parity
    // in practice; we still take the SIMD path for code uniformity and
    // for the x86 deploy targets that benefit from packed exp.
    let (k1_carriers, k2_carriers) = if n_carriers >= 16 {
        crate::spa_simd::compute_k1k2_carriers_simd(t, fast)
    } else {
        let c = fast.c.as_slice();
        let mu = fast.mu.as_slice();
        let one_minus_mu = fast.one_minus_mu.as_slice();
        let c_mu = fast.c_mu.as_slice();
        let c_sq_mu_one_minus_mu = fast.c_sq_mu_one_minus_mu.as_slice();
        let mut k1_sum = 0.0;
        let mut k2_sum = 0.0;
        for i in 0..n_carriers {
            let (k1_i, k2_i) = k1k2_term_precomputed(
                mu[i],
                one_minus_mu[i],
                c[i],
                c_mu[i],
                c_sq_mu_one_minus_mu[i],
                t * c[i],
            );
            k1_sum += k1_i;
            k2_sum += k2_i;
        }
        (k1_sum, k2_sum)
    };
    let k1 = k1_carriers + t * fast.non_carrier_inv_val_c_sq_val_b - fast.val_d_div_val_c;
    let k2 = k2_carriers + fast.non_carrier_inv_val_c_sq_val_b;
    (k1, k2)
}

fn regenie_solve_k1(
    pos_score: bool,
    tval: f64,
    fast: &FastSpaCarriers,
    config: &SpaConfig,
) -> Result<f64, SpaFailure> {
    let (mut min_x, mut max_x) = if tval >= 0.0 {
        (0.0, f64::MAX)
    } else {
        (f64::MIN, 0.0)
    };
    let lambda = if pos_score { 1.0 } else { -1.0 };
    let mut t_old = 0.0;
    let (k1_0, _) = compute_k1k2_fast(lambda * t_old, fast);
    let mut f_old = lambda * k1_0 - tval;

    for _ in 0..config.max_iter {
        let (_, hess) = compute_k1k2_fast(lambda * t_old, fast);
        if hess == 0.0 {
            return Err(SpaFailure::ZeroSecondDerivative);
        }
        let t_new = t_old - f_old / hess;
        let in_bounds = t_new > min_x && t_new < max_x && t_new != 0.0;
        let (t_next, f_new) = if in_bounds {
            let (k1_new, _) = compute_k1k2_fast(lambda * t_new, fast);
            (t_new, lambda * k1_new - tval)
        } else {
            let t_bisect = (min_x + max_x) / 2.0;
            let (k1_bisect, _) = compute_k1k2_fast(lambda * t_bisect, fast);
            (t_bisect, lambda * k1_bisect - tval)
        };
        if f_new.abs() < config.tol {
            return Ok(t_next);
        }
        if in_bounds {
            if f_new > 0.0 {
                max_x = t_next;
            } else {
                min_x = t_next;
            }
        } else if f_new <= 0.0 {
            min_x = t_next;
        } else {
            max_x = t_next;
        }
        t_old = t_next;
        f_old = f_new;
    }
    Err(SpaFailure::RootFindingNonConvergence)
}

/// `ln Phi(r)` of one saddlepoint tail, `r = w + ln(v / w) / w`. A degenerate
/// saddlepoint is the null tail `ln 0.5`.
fn regenie_spa_ln_tail(
    pos_score: bool,
    tval: f64,
    fast: &FastSpaCarriers,
    config: &SpaConfig,
) -> Result<f64, SpaFailure> {
    let root = regenie_solve_k1(pos_score, tval, fast, config)?;
    let lambda_t = if pos_score { root } else { -root };
    let kval = compute_k_fast(lambda_t, fast);
    let k2val = compute_k2_fast(lambda_t, fast);
    if k2val == 0.0 {
        return Err(SpaFailure::ZeroSecondDerivative);
    }

    let w_sq = 2.0 * (root * tval - kval);
    if w_sq < 0.0 {
        return Ok(-std::f64::consts::LN_2);
    }
    let wval = root.signum() * w_sq.sqrt();
    let vval = root * k2val.sqrt();
    if vval == 0.0 || wval.abs() < 1e-6 {
        return Ok(-std::f64::consts::LN_2);
    }
    let rval = wval + (vval / wval).ln() / wval;
    Ok(empiroar_regression::ln_norm_sf(-rval))
}

/// `ln(p1 + p2)` of the REGENIE two-sided sum of the saddlepoint tails.
fn regenie_two_sided_ln_pvalue(
    score_u: f64,
    val_c: f64,
    fast: &FastSpaCarriers,
    config: &SpaConfig,
) -> Result<f64, SpaFailure> {
    let tval = -(score_u / val_c).abs();
    two_sided_ln_p(
        regenie_spa_ln_tail(true, tval, fast, config)?,
        regenie_spa_ln_tail(false, tval, fast, config)?,
    )
}

/// `ln(p1 + p2)` by log-sum-exp.
///
/// A sum above 1 is [`SpaFailure::InvalidPvalue`]. A log p in
/// `(0, f64::EPSILON]` is a p of 1 to rounding and clamps to `0`. `NaN`
/// passes through.
fn two_sided_ln_p(ln_p1: f64, ln_p2: f64) -> Result<f64, SpaFailure> {
    let ln_p = ln_add_exp(ln_p1, ln_p2);
    if ln_p > f64::EPSILON {
        return Err(SpaFailure::InvalidPvalue);
    }
    // `f64::min` would turn a NaN into 0; NaN must reach the caller.
    Ok(if ln_p > 0.0 { 0.0 } else { ln_p })
}

/// `ln(exp(a) + exp(b))` without underflow. `NaN` in either is `NaN`.
#[inline]
fn ln_add_exp(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi == f64::NEG_INFINITY {
        return hi + lo;
    }
    hi + (lo - hi).exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_input() -> (SpaBoundsInput, Vec<f64>) {
        let gmod = vec![0.5, -0.3, 0.8, -0.1, 0.2];
        let phat = vec![0.3, 0.7, 0.2, 0.9, 0.5];
        let val_a: f64 = gmod.iter().zip(phat.iter()).map(|(g, p)| g * p).sum();
        let val_c = 1.5_f64;
        (SpaBoundsInput { gmod, val_c, val_a }, phat)
    }

    fn fast_from_input(input: &SpaBoundsInput, phat: &[f64]) -> FastSpaCarriers {
        // Test helper: treat all entries as carriers so the fast path uses
        // the same complete support as the dense-form toy input.
        FastSpaCarriers::from_carriers(&input.gmod, phat, 0.0, input.val_a, input.val_c)
    }

    #[test]
    fn k_at_zero_is_zero() {
        let (input, phat) = toy_input();
        let fast = fast_from_input(&input, &phat);
        let k0 = compute_k_fast(0.0, &fast);
        assert!(k0.abs() < 1e-12, "K(0) should be 0, got {}", k0);
    }

    #[test]
    fn k1_at_zero_is_zero() {
        let (input, phat) = toy_input();
        let fast = fast_from_input(&input, &phat);
        let (k1_0, _) = compute_k1k2_fast(0.0, &fast);
        assert!(k1_0.abs() < 1e-12, "K'(0) should be 0, got {}", k1_0);
    }

    #[test]
    fn k2_at_zero_is_positive() {
        let (input, phat) = toy_input();
        let fast = fast_from_input(&input, &phat);
        let k2_0 = compute_k2_fast(0.0, &fast);
        assert!(k2_0 > 0.0, "K''(0) should be positive, got {}", k2_0);
    }

    #[test]
    fn fast_k_at_zero_is_stable() {
        let (input, phat) = toy_input();
        let fast = fast_from_input(&input, &phat);
        let k_fast = compute_k_fast(0.0, &fast);
        assert!(
            k_fast.is_finite(),
            "K_fast(0) should be finite, got {}",
            k_fast
        );
    }

    #[test]
    fn spa_symmetric_score_gives_reasonable_pvalue() {
        let gmod = vec![1.0, -1.0, 0.5, -0.5];
        let phat = vec![0.5, 0.5, 0.5, 0.5];
        let val_a: f64 = gmod.iter().zip(phat.iter()).map(|(g, p)| g * p).sum();
        let information = 2.5_f64;
        let input = SpaBoundsInput {
            gmod,
            val_c: information.sqrt(),
            val_a,
        };
        let config = SpaConfig::default();
        let fast = fast_from_input(&input, &phat);

        let result = run_spa(0.5, information, &input, &fast, &config);
        assert!(result.is_ok(), "SPA should succeed for moderate score");
        let spa_res = result.unwrap();
        assert!(
            spa_res.p_value() > 0.0 && spa_res.p_value() <= 1.0,
            "p-value should be in (0,1], got {}",
            spa_res.p_value()
        );
    }

    #[test]
    fn spa_large_z_gives_small_pvalue() {
        // Sanity gate: for a clearly-significant z, SPA must produce a
        // SMALL two-sided p (well below 0.5). Building a CGF that is
        // approximately N(0,1) by using 100 small carriers symmetric
        // around the origin: K2(0) = V, score is many sigma above 0,
        // SPA should put p in the 1e-3..1e-2 range, not ~1.
        let n = 100;
        let mut gmod = Vec::with_capacity(n);
        let mut phat = Vec::with_capacity(n);
        for i in 0..n {
            // Alternate signs so val_a is near zero.
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            gmod.push(sign * 1.0);
            phat.push(0.5);
        }
        let val_a: f64 = gmod.iter().zip(phat.iter()).map(|(g, p)| g * p).sum();
        // V = sum_i gmod_i^2 * phat_i * (1 - phat_i) = 100 * 1 * 0.25 = 25
        let information = 25.0_f64;
        let input = SpaBoundsInput {
            gmod,
            val_c: information.sqrt(),
            val_a,
        };
        let config = SpaConfig::default();
        let fast = fast_from_input(&input, &phat);

        // z = 3 -> raw score = 3 * sqrt(25) = 15
        let score_stat = 15.0;
        let result = run_spa(score_stat, information, &input, &fast, &config)
            .expect("SPA should solve for z=3");
        assert!(
            result.p_value() < 0.05,
            "z=3 two-sided p must be < 0.05 (theoretical ~0.003), got {}",
            result.p_value()
        );
        assert!(
            result.p_value() > 1e-6,
            "z=3 two-sided p shouldn't be vanishingly small, got {}",
            result.p_value()
        );
    }

    #[test]
    fn spa_realistic_imbalanced_case_returns_small_pvalue() {
        // Mimics the actual failing variant: ~11K samples, ~1000 hets,
        // ~547 hom_alt, imbalanced phenotype (~22% cases), z ≈ 2.8 score.
        // Without the two-sided fix this returned ~1.0; with the fix it
        // must be small (on the order of ~0.005 for z ≈ 2.8).
        let n_total = 11477_usize;
        let n_het = 1000_usize;
        let n_hom = 547_usize;
        let case_rate = 0.224_f64; // 2566/11477
                                   // Set phat[i] = case_rate for everyone (very simple null model)
        let mut gmod = Vec::with_capacity(n_total);
        let mut phat = Vec::with_capacity(n_total);
        for i in 0..n_total {
            let g: f64 = if i < n_hom {
                2.0
            } else if i < n_hom + n_het {
                1.0
            } else {
                0.0
            };
            gmod.push(g);
            phat.push(case_rate);
        }
        // val_a = sum gmod * phat = (547*2 + 1000*1) * 0.224 ≈ 469.9
        let val_a: f64 = gmod.iter().zip(phat.iter()).map(|(g, p)| g * p).sum();
        // V = sum w * gmod^2 = 0.224 * 0.776 * (547*4 + 1000*1) ≈ 552.9
        let v_total: f64 = gmod
            .iter()
            .zip(phat.iter())
            .map(|(g, p)| p * (1.0 - p) * g * g)
            .sum();
        let val_c = v_total.sqrt();
        let input = SpaBoundsInput { gmod, val_c, val_a };
        let config = SpaConfig::default();
        let fast = fast_from_input(&input, &phat);

        // u corresponding to z = 2.8 (one-sided ≈ 0.0026, two-sided ≈ 0.005)
        let z_target = 2.8_f64;
        let score_stat = z_target * val_c;

        let result = run_spa(score_stat, v_total, &input, &fast, &config)
            .expect("SPA must solve for z=2.8 imbalanced case");
        eprintln!(
            "score_stat={}, V={}, val_a={}, val_c={}, p={}, chi={}",
            score_stat,
            v_total,
            val_a,
            val_c,
            result.p_value(),
            result.chi_square()
        );
        assert!(
            result.p_value() < 0.05,
            "imbalanced z=2.8 two-sided p must be < 0.05 (theoretical ~0.005), got {}",
            result.p_value()
        );
        assert!(
            result.p_value() > 1e-6,
            "imbalanced z=2.8 two-sided p should be ~0.005, got {}",
            result.p_value()
        );
    }

    #[test]
    fn spa_realistic_imbalanced_case_fast_path() {
        // Same as the dense imbalanced case but driven through the fast
        // carrier-only path. This is what the bridge layer
        // (spa_path::run_spa_correction) actually uses, so a regression
        // here would mean the production code is broken even when the
        // dense path passes.
        let n_total = 11477_usize;
        let n_het = 1000_usize;
        let n_hom = 547_usize;
        let case_rate = 0.224_f64;

        let mut gmod_all: Vec<f64> = Vec::with_capacity(n_total);
        let mut phat_all: Vec<f64> = Vec::with_capacity(n_total);
        for i in 0..n_total {
            let g: f64 = if i < n_hom {
                2.0
            } else if i < n_hom + n_het {
                1.0
            } else {
                0.0
            };
            gmod_all.push(g);
            phat_all.push(case_rate);
        }
        let val_a: f64 = gmod_all
            .iter()
            .zip(phat_all.iter())
            .map(|(g, p)| g * p)
            .sum();
        let v_total: f64 = gmod_all
            .iter()
            .zip(phat_all.iter())
            .map(|(g, p)| p * (1.0 - p) * g * g)
            .sum();
        let val_c = v_total.sqrt();

        // Carriers = first n_hom + n_het entries (gmod != 0)
        let n_carriers = n_hom + n_het;
        let gmod_carrier: Vec<f64> = gmod_all[..n_carriers].to_vec();
        let phat_carrier: Vec<f64> = phat_all[..n_carriers].to_vec();

        // val_d = sum_carrier(gmod * phat) -- same as val_a here since
        // non-carriers all have gmod=0.
        let val_d: f64 = gmod_carrier
            .iter()
            .zip(phat_carrier.iter())
            .map(|(g, p)| g * p)
            .sum();
        // carrier_gres_sq_sum = sum_carrier(w * gmod^2)
        let carrier_gres_sq_sum: f64 = gmod_carrier
            .iter()
            .zip(phat_carrier.iter())
            .map(|(g, p)| p * (1.0 - p) * g * g)
            .sum();
        let val_b = v_total - carrier_gres_sq_sum;

        let input = SpaBoundsInput {
            gmod: gmod_all,
            val_c,
            val_a,
        };
        let fast =
            FastSpaCarriers::from_carriers(&gmod_carrier, &phat_carrier, val_b, val_d, val_c);
        let config = SpaConfig::default();

        let z_target = 2.8_f64;
        let score_stat = z_target * val_c;
        let result = run_spa(score_stat, v_total, &input, &fast, &config)
            .expect("SPA fast path must solve for z=2.8");
        eprintln!(
            "FAST: score_stat={}, V={}, val_a={}, val_b={}, val_d={}, val_c={}, p={}",
            score_stat,
            v_total,
            val_a,
            val_b,
            val_d,
            val_c,
            result.p_value()
        );
        assert!(
            result.p_value() < 0.05,
            "FAST z=2.8 two-sided p must be < 0.05, got {}",
            result.p_value()
        );
        assert!(
            result.p_value() > 1e-6,
            "FAST z=2.8 two-sided p shouldn't be vanishingly small, got {}",
            result.p_value()
        );
    }

    #[test]
    fn spa_solvability_bound_violation() {
        let gmod = vec![0.1];
        let phat = vec![0.5];
        let val_a: f64 = gmod.iter().zip(phat.iter()).map(|(g, p)| g * p).sum();
        let information = 0.01_f64;
        let input = SpaBoundsInput {
            gmod,
            val_c: information.sqrt(),
            val_a,
        };
        let config = SpaConfig::default();
        let fast = fast_from_input(&input, &phat);
        let result = run_spa(10.0, information, &input, &fast, &config);
        assert!(result.is_err(), "SPA should fail for extreme score");
    }

    fn realistic_imbalanced_fast_path_bundle() -> (SpaBoundsInput, FastSpaCarriers, f64, f64) {
        let n_total = 11477_usize;
        let n_het = 1000_usize;
        let n_hom = 547_usize;
        let case_rate = 0.224_f64;

        let mut gmod_all: Vec<f64> = Vec::with_capacity(n_total);
        let mut phat_all: Vec<f64> = Vec::with_capacity(n_total);
        for i in 0..n_total {
            let g: f64 = if i < n_hom {
                2.0
            } else if i < n_hom + n_het {
                1.0
            } else {
                0.0
            };
            gmod_all.push(g);
            phat_all.push(case_rate);
        }
        let val_a: f64 = gmod_all
            .iter()
            .zip(phat_all.iter())
            .map(|(g, p)| g * p)
            .sum();
        let v_total: f64 = gmod_all
            .iter()
            .zip(phat_all.iter())
            .map(|(g, p)| p * (1.0 - p) * g * g)
            .sum();
        let val_c = v_total.sqrt();

        let n_carriers = n_hom + n_het;
        let gmod_carrier: Vec<f64> = gmod_all[..n_carriers].to_vec();
        let phat_carrier: Vec<f64> = phat_all[..n_carriers].to_vec();
        let val_d: f64 = gmod_carrier
            .iter()
            .zip(phat_carrier.iter())
            .map(|(g, p)| g * p)
            .sum();
        let carrier_gres_sq_sum: f64 = gmod_carrier
            .iter()
            .zip(phat_carrier.iter())
            .map(|(g, p)| p * (1.0 - p) * g * g)
            .sum();
        let val_b = v_total - carrier_gres_sq_sum;

        let input = SpaBoundsInput {
            gmod: gmod_all,
            val_c,
            val_a,
        };
        let fast =
            FastSpaCarriers::from_carriers(&gmod_carrier, &phat_carrier, val_b, val_d, val_c);
        let z_target = 2.8_f64;
        let score_stat = z_target * val_c;
        (input, fast, v_total, score_stat)
    }

    /// Golden REGENIE-style two-sided p on the realistic fast-path bundle.
    const REALISTIC_FAST_PATH_REGENIE_P: f64 = 0.005_106_326_980_533_624;

    #[test]
    fn regenie_two_sided_golden_on_realistic_fast_path() {
        let (input, fast, _, score_stat) = realistic_imbalanced_fast_path_bundle();
        let config = SpaConfig::default();
        let p = regenie_two_sided_ln_pvalue(score_stat, input.val_c, &fast, &config)
            .expect("REGENIE tail should solve")
            .exp();
        assert!(
            (p - REALISTIC_FAST_PATH_REGENIE_P).abs() / REALISTIC_FAST_PATH_REGENIE_P < 1e-12,
            "REGENIE two-sided p drifted: got {p:.12e}, expected {:.12e}",
            REALISTIC_FAST_PATH_REGENIE_P
        );
    }

    #[test]
    fn regenie_spa_tail_sums_to_two_sided_on_realistic_fast_path() {
        let (input, fast, _, score_stat) = realistic_imbalanced_fast_path_bundle();
        let config = SpaConfig::default();
        let stats = score_stat / input.val_c;
        let tval = if stats >= 0.0 { -stats } else { stats };
        let p = regenie_two_sided_ln_pvalue(score_stat, input.val_c, &fast, &config)
            .expect("two-sided p")
            .exp();
        let p1 = regenie_spa_ln_tail(true, tval, &fast, &config)
            .expect("pos tail")
            .exp();
        let p2 = regenie_spa_ln_tail(false, tval, &fast, &config)
            .expect("neg tail")
            .exp();
        assert!(
            (p - (p1 + p2)).abs() < 1e-15,
            "dual tails should sum: p={p}, p1+p2={}",
            p1 + p2
        );
    }

    #[test]
    fn ln_add_exp_sums_null_tails_to_one_and_keeps_nan() {
        let null_tail = -std::f64::consts::LN_2;
        assert_eq!(ln_add_exp(null_tail, null_tail), 0.0);
        assert!(ln_add_exp(f64::NAN, -1.0).is_nan());
        assert!(ln_add_exp(-1.0, f64::NAN).is_nan());
        assert!(ln_add_exp(f64::NAN, f64::NEG_INFINITY).is_nan());
        assert_eq!(
            ln_add_exp(f64::NEG_INFINITY, f64::NEG_INFINITY),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn two_sided_ln_p_rejects_a_tail_sum_above_one() {
        let got = two_sided_ln_p(0.9_f64.ln(), 0.3_f64.ln());
        assert!(matches!(got, Err(SpaFailure::InvalidPvalue)), "{got:?}");
    }

    #[test]
    fn two_sided_ln_p_of_two_null_tails_is_exactly_zero() {
        let got = two_sided_ln_p(0.5_f64.ln(), 0.5_f64.ln()).expect("p = 1");
        assert_eq!(got.to_bits(), 0.0_f64.to_bits());
    }

    /// `ln(1 + e^-40)` is `4.2e-18`, a p of 1 to rounding; `ln(1 + 4 eps)`
    /// is past the rounding allowance.
    #[test]
    fn two_sided_ln_p_clamps_only_a_sum_within_epsilon_of_one() {
        let within = ln_add_exp(0.0, -40.0);
        assert!(within > 0.0 && within <= f64::EPSILON, "{within:e}");
        let got = two_sided_ln_p(0.0, -40.0).expect("rounding above 1");
        assert_eq!(got.to_bits(), 0.0_f64.to_bits());

        let beyond = two_sided_ln_p(0.0, (4.0 * f64::EPSILON).ln());
        assert!(
            matches!(beyond, Err(SpaFailure::InvalidPvalue)),
            "{beyond:?}"
        );
    }

    #[test]
    fn two_sided_ln_p_passes_nan_to_the_result_mapping_which_rejects_it() {
        let ln_p = two_sided_ln_p(f64::NAN, -1.0).expect("NaN is not a sum above 1");
        assert!(ln_p.is_nan());
        let mapped = SpaResult::from_ln_p(ln_p);
        assert!(
            matches!(mapped, Err(SpaFailure::InvalidPvalue)),
            "{mapped:?}"
        );
    }

    #[test]
    fn two_sided_ln_p_with_one_empty_tail_is_the_other_tail() {
        assert_eq!(two_sided_ln_p(f64::NEG_INFINITY, -3.0).unwrap(), -3.0);
        assert_eq!(two_sided_ln_p(-3.0, f64::NEG_INFINITY).unwrap(), -3.0);
    }

    #[test]
    fn two_sided_ln_p_with_both_tails_empty_is_rejected_by_the_result_mapping() {
        let ln_p = two_sided_ln_p(f64::NEG_INFINITY, f64::NEG_INFINITY).expect("p = 0");
        assert_eq!(ln_p, f64::NEG_INFINITY);
        let mapped = SpaResult::from_ln_p(ln_p);
        assert!(
            matches!(mapped, Err(SpaFailure::InvalidPvalue)),
            "{mapped:?}"
        );
    }

    #[test]
    fn spa_result_of_a_zero_log_p_is_p_one_and_chi_square_zero() {
        let result = SpaResult::from_ln_p(0.0).expect("p = 1");
        assert_eq!(result.p_value(), 1.0);
        assert_eq!(result.chi_square(), 0.0);
    }

    /// Two tails far below the f64 range: `ln(e^-2000 + e^-2001)` is
    /// `-2000 + ln(1 + e^-1)`.
    #[test]
    fn ln_add_exp_stays_finite_below_double_range() {
        let got = ln_add_exp(-2001.0, -2000.0);
        let want = -2000.0 + (-1.0_f64).exp().ln_1p();
        assert!((got - want).abs() <= 4.0 * f64::EPSILON * want.abs());
    }

    /// Build SPA inputs for a rare, imbalanced, case-enriched variant using the
    /// same carrier-only fast-path quantities the production bridge computes
    /// (`spa_path::run_spa_correction`): `mac` het carriers in a cohort of
    /// `n_total` with baseline `case_rate`, of which `case_carriers` are cases.
    ///
    /// Crucially this carries a NONZERO non-carrier quadratic `val_b` (what
    /// covariate residualization produces in real data); with `val_b = 0` the
    /// solve hits `ZeroSecondDerivative` instead and never reaches the degenerate
    /// p, which is why the bug only shows up with a realistic non-carrier term.
    ///
    /// Returns `(input, fast, information, score_stat)` ready for [`run_spa`].
    pub(super) fn prod_like_rare_spa_case(
        mac: usize,
        case_rate: f64,
        case_carriers: usize,
        n_total: usize,
    ) -> (SpaBoundsInput, FastSpaCarriers, f64, f64) {
        assert!(case_carriers <= mac && mac < n_total);
        let gmod_carrier = vec![1.0_f64; mac]; // het residual ~ 1 for a rare variant
        let phat_carrier = vec![case_rate; mac];

        let carrier_var = mac as f64 * case_rate * (1.0 - case_rate);
        let val_d = mac as f64 * case_rate; // sum_carrier(gmod * phat)
                                            // Non-carrier quadratic: each non-carrier's residualized gmod has
                                            // variance ~ mac/n_total under covariate adjustment, so the aggregate
                                            // non-carrier term is on the same scale as the carrier variance.
        let s2 = mac as f64 / n_total as f64;
        let val_b = (n_total - mac) as f64 * case_rate * (1.0 - case_rate) * s2;

        let information = carrier_var + val_b;
        let val_c = information.sqrt();
        let val_a = val_d; // non-carrier gmod mean ~ 0

        // U = sum gmod * (y - phat): case carriers contribute (1 - phat), control
        // carriers contribute -phat.
        let score_stat =
            case_carriers as f64 * (1.0 - case_rate) - (mac - case_carriers) as f64 * case_rate;

        let input = SpaBoundsInput {
            gmod: gmod_carrier.clone(),
            val_c,
            val_a,
        };
        let fast =
            FastSpaCarriers::from_carriers(&gmod_carrier, &phat_carrier, val_b, val_d, val_c);
        (input, fast, information, score_stat)
    }

    /// Near-separated rare variant (`r ≈ 0.90`) that REGENIE still SPA-corrects:
    /// empiroar must emit a finite positive p, not reject mid-range.
    #[test]
    fn run_spa_succeeds_on_rare_near_separation_finite_tiny_p() {
        let config = SpaConfig::default();
        let (input, fast, information, score_stat) =
            prod_like_rare_spa_case(126, 0.045, 113, 360_000);
        let (lim_low, lim_high) = solvability_bounds(&input);
        let r = score_separation_ratio(score_stat, lim_low, lim_high);
        assert!(
            r < SPA_MAX_SEPARATION_FRACTION,
            "fixture should sit below the REGENIE-aligned guard: r={r:.6}"
        );

        let result = run_spa(score_stat, information, &input, &fast, &config)
            .expect("REGENIE-aligned guard should allow SPA");

        assert!(
            result.p_value().is_finite() && result.p_value() > 0.0 && result.p_value() <= 1.0,
            "SPA p must be a valid probability, got {}",
            result.p_value()
        );
        assert!(result.chi_square().is_finite() && result.chi_square() > 0.0);
    }

    /// `-log10(Phi(r1) + Phi(r2))` at 50 digits (mpmath `ncdf`) over the f64
    /// saddlepoint `r = w + ln(v / w) / w` of each tail on the
    /// `prod_like_rare_spa_case(260, 0.02, 234, 360_000)` fixture:
    /// `r1 = -9.91393746433480345e1`, `r2 = -3.87526325831786878e1`
    /// (p ~ 8.09e-329).
    const RARE_QUASI_SEPARATION_NEG_LOG10_P: f64 = 328.092_138_859_031_5;

    /// Deep quasi-separation whose two-sided tail lies below the f64 range.
    ///
    /// `MAC = 260`, `234 / 260` carriers are cases, separation ratio ~0.90.
    /// The p floors at `P_FLOOR` and the chi-square carries the unfloored tail.
    #[test]
    fn run_spa_floors_rare_quasi_separation_tail_below_double_range() {
        let config = SpaConfig::default();
        let (input, fast, information, score_stat) =
            prod_like_rare_spa_case(260, 0.02, 234, 360_000);

        let result = run_spa(score_stat, information, &input, &fast, &config)
            .expect("a tail below the f64 range is a valid correction");

        assert_eq!(result.p_value(), crate::stats::P_FLOOR);
        let neg_log10_p = empiroar_regression::neg_log10_chi2_1df_sf(result.chi_square());
        assert!(
            (neg_log10_p - RARE_QUASI_SEPARATION_NEG_LOG10_P).abs()
                <= 1e-9 * RARE_QUASI_SEPARATION_NEG_LOG10_P,
            "-log10 p from chi-square {neg_log10_p} vs reference {RARE_QUASI_SEPARATION_NEG_LOG10_P}"
        );
    }

    /// Intercept-only SPA inputs for a common variant, assembled the way
    /// `spa_path::assemble_spa_from_carrier` does: `x_alpha = mean dosage`,
    /// `mu = n_cases / n_total` for every sample, carriers exact, non-carriers
    /// in the quadratic background, and `gmod` holding the two support sums.
    ///
    /// `case_homs` / `case_hets` of the `homs` / `hets` carriers are cases.
    /// Returns `(input, fast, information, score_stat)` ready for [`run_spa`].
    pub(super) fn intercept_only_common_variant_spa_case(
        n_total: usize,
        n_cases: usize,
        (homs, case_homs): (usize, usize),
        (hets, case_hets): (usize, usize),
    ) -> (SpaBoundsInput, FastSpaCarriers, f64, f64) {
        let mu = n_cases as f64 / n_total as f64;
        let weight = mu * (1.0 - mu);
        let n_carriers = homs + hets;
        let x_alpha = (2 * homs + hets) as f64 / n_total as f64;
        let (hom_gmod, het_gmod, nc_gmod) = (2.0 - x_alpha, 1.0 - x_alpha, -x_alpha);
        let n_non_carriers = (n_total - n_carriers) as f64;
        let case_non_carriers = (n_cases - case_homs - case_hets) as f64;

        let mut gmod = vec![hom_gmod; homs];
        gmod.resize(n_carriers, het_gmod);
        let phat = vec![mu; n_carriers];
        let carrier_gmod_sum: f64 = gmod.iter().sum();
        let carrier_gres_sq_sum: f64 = gmod.iter().map(|g| weight * g * g).sum();
        let information = carrier_gres_sq_sum + n_non_carriers * weight * nc_gmod * nc_gmod;
        let val_d = carrier_gmod_sum * mu;
        let val_a = val_d + n_non_carriers * nc_gmod * mu;
        let score_stat = hom_gmod * (case_homs as f64 - homs as f64 * mu)
            + het_gmod * (case_hets as f64 - hets as f64 * mu)
            + nc_gmod * (case_non_carriers - n_non_carriers * mu);

        let input = SpaBoundsInput {
            gmod: vec![carrier_gmod_sum, n_non_carriers * nc_gmod],
            val_c: information.sqrt(),
            val_a,
        };
        let fast = FastSpaCarriers::from_carriers(
            &gmod,
            &phat,
            information - carrier_gres_sq_sum,
            val_d,
            information.sqrt(),
        );
        (input, fast, information, score_stat)
    }

    /// Common variant, 790 cases in 400,000: score chi-square ~4,466 with the
    /// separation ratio ~0.015, so SPA applies, yet both saddlepoint tails lie
    /// below the smallest positive f64.
    fn hfe_shaped_spa_case() -> (SpaBoundsInput, FastSpaCarriers, f64, f64) {
        let case =
            intercept_only_common_variant_spa_case(400_000, 790, (1_440, 250), (45_120, 225));
        let (input, _, information, score_stat) = &case;
        let (lim_low, lim_high) = solvability_bounds(input);
        let ratio = score_separation_ratio(*score_stat, lim_low, lim_high);
        assert!(ratio < SPA_MAX_SEPARATION_FRACTION, "ratio {ratio}");
        let chi_square = score_stat * score_stat / information;
        assert!((4_000.0..4_500.0).contains(&chi_square), "chi {chi_square}");
        case
    }

    /// `-log10(Phi(r1) + Phi(r2))` at 50 digits (mpmath `ncdf`) over the f64
    /// saddlepoint `r = w + ln(v / w) / w` of each tail on
    /// [`hfe_shaped_spa_case`]: `r1 = -1.73054873939072962e2`,
    /// `r2 = -4.16496505137182567e1` (p ~ 1.98e-379).
    const HFE_SHAPED_SPA_NEG_LOG10_P: f64 = 378.702_834_376_750_4;

    #[test]
    fn spa_tail_below_double_range_returns_floored_p() {
        let (input, fast, information, score_stat) = hfe_shaped_spa_case();
        let result = run_spa(
            score_stat,
            information,
            &input,
            &fast,
            &SpaConfig::default(),
        )
        .expect("an SPA tail below the f64 range is a valid correction");
        assert_eq!(result.p_value(), crate::stats::P_FLOOR);
    }

    #[test]
    fn spa_tail_below_double_range_chi_square_carries_the_unfloored_p() {
        let (input, fast, information, score_stat) = hfe_shaped_spa_case();
        let result = run_spa(
            score_stat,
            information,
            &input,
            &fast,
            &SpaConfig::default(),
        )
        .expect("an SPA tail below the f64 range is a valid correction");
        let neg_log10_p = empiroar_regression::neg_log10_chi2_1df_sf(result.chi_square());
        assert!(
            (neg_log10_p - HFE_SHAPED_SPA_NEG_LOG10_P).abs() <= 1e-9 * HFE_SHAPED_SPA_NEG_LOG10_P,
            "-log10 p from chi-square {neg_log10_p} vs reference {HFE_SHAPED_SPA_NEG_LOG10_P}"
        );
    }

    /// The published all-controls diagnostic, through `run_spa`.
    ///
    /// Five rare homozygotes, all controls, N = 200_000, μ = 0.16, root
    /// tolerance 1e-10. This test locks the published numbers against a
    /// hand-built rare-allele partition; it does not call the production
    /// carrier walk. The production-path lock is in `spa_path`. Measured on
    /// this solver before the assertion was pinned:
    ///
    /// | calculation | p-value |
    /// |---|---:|
    /// | fast, minor-allele carriers | 0.887677328410 |
    /// | fast, ALT-major carriers | 0.329107940174 |
    /// | full, either coding | 0.88766859 |
    ///
    /// Those are the issue's printed digits. A fix that still partitions on
    /// stored ALT dosage keeps the 0.33 row. A fix that visits the rare allele
    /// in both codings makes the two fast rows agree with the full row.
    #[test]
    fn issue_1160_all_controls_fast_spa_is_invariant_to_allele_reversal() {
        fn p(major: bool, full: bool) -> f64 {
            let n = 200_000;
            let mu = 0.16;
            let g: Vec<f64> = (0..n)
                .map(|i| {
                    let minor = if i < 5 { 2.0 } else { 0.0 };
                    if major {
                        2.0 - minor
                    } else {
                        minor
                    }
                })
                .collect();
            let mean = g.iter().sum::<f64>() / n as f64;
            let r: Vec<f64> = g.iter().map(|x| x - mean).collect();
            let variance = mu * (1.0 - mu) * r.iter().map(|x| x * x).sum::<f64>();
            let (mut exact, mut probabilities) = (Vec::new(), Vec::new());
            let (mut b, mut d) = (0.0, 0.0);
            for (&dosage, &residual) in g.iter().zip(&r) {
                // Rare-allele carriers, not stored-ALT dosage. `dosage != 0`
                // is the bug: on the major coding it selects the common allele.
                let rare = if major { dosage < 2.0 } else { dosage > 0.0 };
                if full || rare {
                    exact.push(residual);
                    probabilities.push(mu);
                    d += residual * mu;
                } else {
                    b += residual * residual * mu * (1.0 - mu);
                }
            }
            let bounds = SpaBoundsInput {
                val_a: r.iter().sum::<f64>() * mu,
                val_c: variance.sqrt(),
                gmod: r,
            };
            let fast =
                FastSpaCarriers::from_carriers(&exact, &probabilities, b, d, variance.sqrt());
            // Score follows the coding. The issue's table uses ±1.6, which is
            // Σ(g − mean)(y − μ) when every rare homozygote is a control.
            let u = if major { 1.6 } else { -1.6 };
            run_spa(
                u,
                variance,
                &bounds,
                &fast,
                &SpaConfig {
                    tol: 1e-10,
                    max_iter: 1000,
                },
            )
            .expect("all-controls SPA must converge")
            .p_value()
        }

        let minor = p(false, false);
        let major = p(true, false);
        let full_minor = p(false, true);
        let full_major = p(true, true);

        assert!(
            (full_minor - 0.887668595413).abs() < 1e-12,
            "full CGF left the reproduced issue row: {full_minor}"
        );
        assert!(
            (full_minor - full_major).abs() < 1e-7,
            "full CGF changed under allele reversal: minor={full_minor}, major={full_major}"
        );
        assert!(
            (minor - 0.887677328410).abs() < 1e-12,
            "minor-carrier fast SPA left the reproduced issue row: {minor}"
        );
        // The unfixed ALT-major row is 0.329107940174. An absolute 1e-4 bound
        // still passes that gap against 0.8877, so the check is relative.
        assert!(
            (minor - major).abs() <= 1e-6 * minor,
            "fast SPA changes under allele reversal: minor={minor:.12}, major={major:.12}"
        );
        assert!(
            (minor - full_minor).abs() <= 1e-3 * full_minor,
            "minor-carrier fast SPA {minor} left the full CGF {full_minor}"
        );
    }
}

#[cfg(test)]
mod tail_bench;
