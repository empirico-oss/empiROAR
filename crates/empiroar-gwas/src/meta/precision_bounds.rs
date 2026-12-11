//! Forward-error bounds and ULP measures shared by the meta precision gates
//! (`aggregator::mp_reference_tests` against the 50-digit reference,
//! `plink_oracle_tests` against PLINK 1.9 doubles).
//!
//! Every bound is in `u = f64::EPSILON / 2` and is derived on its own function.

/// Unit roundoff of `f64`.
pub(super) const U: f64 = f64::EPSILON / 2.0;

fn ordered_f64(x: f64) -> i128 {
    let bits = x.to_bits() as i64;
    i128::from(if bits < 0 { i64::MIN - bits } else { bits })
}

pub(super) fn ulps_f64(a: f64, b: f64) -> u64 {
    (ordered_f64(a) - ordered_f64(b)).unsigned_abs() as u64
}

/// `|got - reference| / |reference|`, or the absolute error when the reference
/// is 0.
pub(super) fn rel_error(got: f64, reference: f64) -> f64 {
    let abs = (got - reference).abs();
    if reference == 0.0 {
        abs
    } else {
        abs / reference.abs()
    }
}

pub(super) fn median(sorted: &[f64]) -> f64 {
    sorted[(sorted.len() - 1) / 2]
}

/// `sum(w_i |beta_i|) / sum(w_i)` with `w_i = 1 / (se_i^2 + tau2)`: the
/// magnitude the pooled beta's absolute error scales with. Equals `|beta|`
/// when every beta has one sign, and exceeds it by the cancellation factor
/// when they do not.
pub(super) fn weighted_abs_beta(inputs: &[(f64, f64)], tau2: f64) -> f64 {
    let (mut sum_w, mut sum_wb) = (0.0_f64, 0.0_f64);
    for &(beta, se) in inputs {
        let w = 1.0 / (se.powi(2) + tau2);
        sum_w += w;
        sum_wb += w * beta.abs();
    }
    sum_wb / sum_w
}

pub(super) fn min_variance(inputs: &[(f64, f64)], tau2: f64) -> f64 {
    inputs
        .iter()
        .map(|&(_, se)| se.powi(2) + tau2)
        .fold(f64::INFINITY, f64::min)
}

/// Pooled beta, absolute. With per-weight relative error `ε` (`2u` for
/// `fl(1/fl(se^2))`; `3u + δ` for the random-effects weight, where `δ` is the
/// weight's relative error from `tau2`), perturbing the weights moves the
/// weighted mean by at most `2ε S`, `S = sum(w|beta|)/sum(w)`. Rounding the
/// `k` products and the two recursive sums adds `(2k - 1) u S`, the final
/// division (or a reciprocal and a product) `2u |beta|`, parsing a reference
/// to `f64` another `u |beta|`, and `|beta| <= S`. Total `(2ε + (2k + 2) u) S`:
/// `(2k + 6) u S` for fixed effect and `((2k + 8) u + 2δ) S` for random
/// effects, both under `((2k + 8) u + 2δ) S = ((k + 4) EPS + 2δ) S`. `S` is
/// what makes the bound condition-aware: nearly cancelling betas lose relative
/// precision in any summation order.
pub(super) fn beta_bound(k: usize, delta: f64, s: f64) -> f64 {
    ((2 * k + 8) as f64 * U + 2.0 * delta) * s
}

/// Pooled SE, relative. The weight sum is `k` positive terms of relative error
/// `ε`, so it is within `ε + (k - 1) u`; the reciprocal adds `u`, the square
/// root halves the relative error and adds `u`, and parsing the reference adds
/// `u`: `(ε + k u)/2 + 2u`. Fixed effect (`ε = 2u`) is `(k + 6) u / 2`, random
/// effects `(k + 7) u / 2 + δ/2`, both under `(k + 4) u + δ/2` for `k >= 1`.
/// The slack over the first-order term covers the `O(k^2 u^2)` remainder for
/// `k <= MAX_COHORTS`.
pub(super) fn se_rel_bound(k: usize, delta: f64) -> f64 {
    (k + 4) as f64 * U + delta / 2.0
}

/// Cochran's Q, absolute, as computed against the computed fixed-effect beta.
/// With `e = beta_hat - beta_FE`, `sum w (beta_i - beta_hat)^2 = Q + W e^2`
/// exactly, because `sum w (beta_i - beta_FE) = 0`. Each term then carries the
/// weight's `2u`, three roundings in `fl(diff)^2 * w`, and the sum `(k - 1) u`:
/// `|ΔQ| <= W e^2 + (k + 6) u (Q + W e^2)`, with `e <= beta_bound`.
pub(super) fn q_stat_bound(k: usize, q: f64, sum_w: f64, beta_abs: f64) -> f64 {
    let shift = sum_w * beta_abs * beta_abs;
    shift + (k + 6) as f64 * U * (q + shift)
}

/// Relative error of the DerSimonian-Laird `c` as `aggregator::dl_c`
/// evaluates it: `sum_i w_i R_i / (w_i + R_i)`, `R_i = sum_{j != i} w_j` from
/// prefix and suffix sums. `c` is homogeneous of degree one in the weights
/// with non-negative partial derivatives, so the weights' own `2u` moves it
/// by at most `2u c`. `R_i` is within `(k - 1) u`, and a term's relative
/// sensitivity to it is `w_i / W <= 1` because numerator and denominator share
/// it; the product, sum and quotient add `3u`, the outer sum of `k` positive
/// terms `(k - 1) u`, and the reference parse `u`: `(2k + 4) u`, under
/// `(2k + 8) u` with the slack covering second-order terms. No weight ratio
/// enters.
pub(super) fn dl_c_rel_bound(k: usize) -> f64 {
    (2 * k + 8) as f64 * U
}

/// Relative error of `c` evaluated as `fl(W - fl(sum(w^2)) / W)`, the textbook
/// form PLINK's evaluation is assumed to follow. `W` is
/// within `(k + 1) u W`, `sum(w^2)` within `(k + 4) u sum(w^2)`, the quotient
/// within `(2k + 6) u sum(w^2)/W`, and the subtraction adds `u c`. With
/// `sum(w^2)/W <= W` the absolute error is under `(3k + 7) u W`, so relative
/// to `c` it is `(3k + 7) u W / c`. The reference parse adds `u <= u W / c`
/// (`c <= W`), giving `(3k + 8) u W / c`: amplified by `W / c`, which is
/// unbounded when one weight dominates.
pub(super) fn dl_c_naive_rel_bound(k: usize, sum_w: f64, c: f64) -> f64 {
    (3 * k + 8) as f64 * U * sum_w / c
}

/// `tau2 = max(0, (Q - df) / c)`, absolute, for `c` within `c_rel` and Q
/// within `dq`. The clamp is 1-Lipschitz. When `Q + ΔQ < df` the unclamped
/// value is negative for every admissible `Q` and the output must be exactly
/// `0`. Otherwise `|Δtau2| <= ΔQ / c + |t| (c_rel + 3u)` with `t = (Q - df)/c`:
/// the subtraction, the division and the reference parse each add `u |t|`.
pub(super) fn tau2_bound(q_stat: f64, df: u32, c: f64, c_rel: f64, dq: f64) -> f64 {
    let df = f64::from(df);
    if q_stat + dq < df {
        return 0.0;
    }
    let t = (q_stat - df) / c;
    dq / c + t.abs() * (c_rel + 3.0 * U)
}
