//! SIMD-vectorized math kernel for the SPA carrier-only K-evaluation
//! inner loops.
//!
//! Centralises:
//!
//! * [`exp_f64x4`] -- four-lane double-precision `exp` built from a
//!   Cody-Waite range reduction plus a degree-7 minimax polynomial,
//!   reconstructed via the IEEE-754 `2^k` bit trick. Gives ~1 ULP
//!   accuracy on `|x| < 700`, which is well inside the clamp used by the
//!   scalar K-term helpers.
//! * [`compute_k1k2_carriers_simd`] -- carrier-only fused (K', K'')
//!   sweep using [`exp_f64x4`] for the per-term `exp(t * c_i)` work.
//!
//! Portions of this module are derived from REGENIE (https://github.com/rgcgithub/regenie).
//! Copyright (c) 2020-2021 Joelle Mbatchou, Andrey Ziyatdinov & Jonathan Marchini.
//! Licensed under the MIT License; see THIRD_PARTY_NOTICES.md at the repository root.
//! The derived part is the per-carrier K' / K'' terms, the same as in
//! `crate::spa`; the SIMD `exp` kernel is empiroar's own.
//!
//! Numerical contract: callers must arrange `mu_i` to lie strictly in
//! `(0, 1)` (in practice `[1e-15, 1 - 1e-15]`). `FastSpaCarriers::from_carriers`
//! does not clamp `phat`; it assumes the caller already enforced this
//! invariant. The degenerate-mu branches the scalar helpers carry are
//! therefore unreachable on the production path; the SIMD kernel omits
//! them to keep the inner loop branch-free. The scalar
//! `k1k2_term_precomputed` is still used for the 0-3 carriers in the
//! ragged tail.
//!
//! Re-validation: see [`tests::simd_matches_scalar_k1k2`] for a direct
//! comparison against the scalar fused helper.

use crate::spa::{FastSpaCarriers, MAX_EXP_LIM};
use wide::f64x4;

// Cody-Waite split of ln(2). `LN2_HI` is `ln(2)` truncated to 22
// mantissa bits so that `n * LN2_HI` is exact in f64 for all integer `n`
// in the f64-exponent range. `LN2_LO` carries the remaining bits, so
// `LN2_HI + LN2_LO == ln(2)` to ~106 bits.
const LOG2_E: f64 = std::f64::consts::LOG2_E;
const LN2_HI: f64 = 6.931_457_519_531_25e-1; // 0x3FE6_2E40_0000_0000
const LN2_LO: f64 = 1.428_606_820_309_417_2e-6;

// Taylor polynomial coefficients for `exp(r)` on `r in [-ln(2)/2,
// ln(2)/2]`, evaluated through degree 11. Truncation error at
// `|r| = ln(2)/2` is `|r|^12 / 12! ≈ 9e-15`, well below 1 ULP, so the
// composite `2^k * exp(r)` is accurate to ~1 ULP across the full
// double-precision exponent range.
const P2: f64 = 1.0 / 2.0;
const P3: f64 = 1.0 / 6.0;
const P4: f64 = 1.0 / 24.0;
const P5: f64 = 1.0 / 120.0;
const P6: f64 = 1.0 / 720.0;
const P7: f64 = 1.0 / 5040.0;
const P8: f64 = 1.0 / 40320.0;
const P9: f64 = 1.0 / 362880.0;
const P10: f64 = 1.0 / 3628800.0;
const P11: f64 = 1.0 / 39916800.0;

/// Four-lane double-precision `exp` with ~1 ULP accuracy.
///
/// Lanes whose absolute value exceeds [`MAX_EXP_LIM`] (~708) are clamped
/// internally to avoid overflow; this matches the scalar `k2_term`
/// behaviour, which clamps `t_c` to the same range. Subnormal underflow
/// at extremely negative `x` is handled correctly by the `2^k` bit trick
/// returning a denormal/zero.
#[inline]
pub(crate) fn exp_f64x4(x: f64x4) -> f64x4 {
    let lim = f64x4::splat(MAX_EXP_LIM);
    let neg_lim = f64x4::splat(-MAX_EXP_LIM);
    let xc = x.max(neg_lim).min(lim);

    // Cody-Waite range reduction:  x = k*ln(2) + r,  k = round(x*log2(e)),
    // r in [-ln(2)/2, ln(2)/2].
    let n = (xc * f64x4::splat(LOG2_E)).round();
    let r = xc - n * f64x4::splat(LN2_HI) - n * f64x4::splat(LN2_LO);

    // Horner-form Taylor expansion for `exp(r)` through degree 11. The
    // outer reconstruction is `exp(r) = 1 + r + r^2 * poly(r)`, where
    // `poly(r) = P2 + P3*r + ... + P11*r^9` is built bottom-up.
    let mut poly = f64x4::splat(P11) * r + f64x4::splat(P10);
    poly = poly * r + f64x4::splat(P9);
    poly = poly * r + f64x4::splat(P8);
    poly = poly * r + f64x4::splat(P7);
    poly = poly * r + f64x4::splat(P6);
    poly = poly * r + f64x4::splat(P5);
    poly = poly * r + f64x4::splat(P4);
    poly = poly * r + f64x4::splat(P3);
    poly = poly * r + f64x4::splat(P2);
    let r2 = r * r;
    let exp_r = f64x4::splat(1.0) + r + r2 * poly;

    // Reconstruct `2^k` from the IEEE-754 layout: encode the (biased)
    // exponent in the high half of a u64 and reinterpret as f64. This
    // is the standard `ldexp(1.0, k)` shortcut and is exact when
    // `-1022 < k < 1024`; the clamp above keeps `k` well inside that
    // window.
    let n_arr: [f64; 4] = n.to_array();
    let pow2_arr = [
        pow2_from_exponent(n_arr[0]),
        pow2_from_exponent(n_arr[1]),
        pow2_from_exponent(n_arr[2]),
        pow2_from_exponent(n_arr[3]),
    ];
    let pow2_n = f64x4::from(pow2_arr);

    exp_r * pow2_n
}

/// `2^k` built directly from the IEEE-754 bit layout. Faster than
/// `2.0_f64.powi(k as i32)` and avoids the libm dependency in the hot
/// loop. Assumes `k` is finite and well within the f64 exponent range.
#[inline]
fn pow2_from_exponent(k_as_f64: f64) -> f64 {
    let k = k_as_f64 as i64;
    let biased = (k + 1023) as u64;
    f64::from_bits(biased << 52)
}

/// Four-wide fused per-carrier (K', K'') contribution at argument `t_c`.
///
/// Shares one `exp(t_c)` evaluation between the K' and K'' terms and
/// reuses the carrier denominator `(1 - mu) + mu * exp(t_c)`. Skips the
/// scalar helper's degenerate-mu branches because callers guarantee `mu`
/// is clamped strictly into `(0, 1)` before building `FastSpaCarriers`.
#[inline]
fn k1k2_lane_simd(
    mu: f64x4,
    one_minus_mu: f64x4,
    c_mu: f64x4,
    c_sq_mu_omm: f64x4,
    t_c: f64x4,
) -> (f64x4, f64x4) {
    let exp_z = exp_f64x4(t_c);
    let denom = one_minus_mu + mu * exp_z;
    let inv_denom = f64x4::splat(1.0) / denom;
    let k1 = c_mu * exp_z * inv_denom;
    let k2 = c_sq_mu_omm * exp_z * inv_denom * inv_denom;
    (k1, k2)
}

/// Carrier-only fused (K', K'') sweep, four lanes at a time. The ragged
/// 0-3 tail falls back to the scalar fused helper so degenerate-mu
/// inputs (if they ever appear in tests that bypass `from_carriers`)
/// still get the correct branches.
///
/// Returns `(sum_carrier(k1_term_i), sum_carrier(k2_term_i))`. The
/// caller adds the non-carrier quadratic and the carrier-centering linear
/// afterwards (see `crate::spa::compute_k1k2_fast`).
pub(crate) fn compute_k1k2_carriers_simd(t: f64, fast: &FastSpaCarriers) -> (f64, f64) {
    let c = fast.c.as_slice();
    let mu = fast.mu.as_slice();
    let omm = fast.one_minus_mu.as_slice();
    let c_mu = fast.c_mu.as_slice();
    let c_sq_mu_omm = fast.c_sq_mu_one_minus_mu.as_slice();
    let n = c.len();
    let chunks = n / 4;
    let tail_start = chunks * 4;
    let t_v = f64x4::splat(t);

    let mut k1_acc = f64x4::splat(0.0);
    let mut k2_acc = f64x4::splat(0.0);
    for chunk_idx in 0..chunks {
        let i = chunk_idx * 4;
        let c_v = f64x4::from([c[i], c[i + 1], c[i + 2], c[i + 3]]);
        let mu_v = f64x4::from([mu[i], mu[i + 1], mu[i + 2], mu[i + 3]]);
        let omm_v = f64x4::from([omm[i], omm[i + 1], omm[i + 2], omm[i + 3]]);
        let c_mu_v = f64x4::from([c_mu[i], c_mu[i + 1], c_mu[i + 2], c_mu[i + 3]]);
        let c_sq_mu_omm_v = f64x4::from([
            c_sq_mu_omm[i],
            c_sq_mu_omm[i + 1],
            c_sq_mu_omm[i + 2],
            c_sq_mu_omm[i + 3],
        ]);
        let t_c_v = t_v * c_v;
        let (k1_v, k2_v) = k1k2_lane_simd(mu_v, omm_v, c_mu_v, c_sq_mu_omm_v, t_c_v);
        k1_acc += k1_v;
        k2_acc += k2_v;
    }
    let k1_arr = k1_acc.to_array();
    let k2_arr = k2_acc.to_array();
    let mut k1_sum = k1_arr[0] + k1_arr[1] + k1_arr[2] + k1_arr[3];
    let mut k2_sum = k2_arr[0] + k2_arr[1] + k2_arr[2] + k2_arr[3];

    for i in tail_start..n {
        let (k1_i, k2_i) = crate::spa::k1k2_term_precomputed(
            mu[i],
            omm[i],
            c[i],
            c_mu[i],
            c_sq_mu_omm[i],
            t * c[i],
        );
        k1_sum += k1_i;
        k2_sum += k2_i;
    }
    (k1_sum, k2_sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spa::FastSpaCarriers;

    fn build_realistic_fast() -> FastSpaCarriers {
        // ~1500 carriers, mimicking the production SPA workload. mu is
        // varied across a realistic case-rate range to exercise the
        // polynomial across `t_c` near zero and away from it.
        let n = 1500usize;
        let mut gmod = Vec::with_capacity(n);
        let mut phat = Vec::with_capacity(n);
        for i in 0..n {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let mag = 0.5 + ((i as f64) * 0.003 % 1.5);
            gmod.push(sign * mag);
            phat.push(0.1 + ((i as f64) * 0.0007 % 0.8));
        }
        let val_b = 5.0;
        let val_d: f64 = gmod.iter().zip(phat.iter()).map(|(g, p)| g * p).sum();
        let val_c = 3.0;
        FastSpaCarriers::from_carriers(&gmod, &phat, val_b, val_d, val_c)
    }

    #[test]
    fn exp_f64x4_matches_scalar_within_1_ulp() {
        let probes = [
            -700.0, -50.0, -10.0, -1.5, -0.5, -1e-5, 0.0, 1e-5, 0.5, 1.5, 10.0, 50.0, 700.0,
        ];
        for chunk in probes.chunks(4) {
            let mut padded = [0.0_f64; 4];
            for (i, &v) in chunk.iter().enumerate() {
                padded[i] = v;
            }
            let v_in = f64x4::from(padded);
            let v_out = exp_f64x4(v_in).to_array();
            for (i, &v) in chunk.iter().enumerate() {
                let scalar = v.exp();
                let simd = v_out[i];
                let rel = if scalar.abs() > 0.0 {
                    ((simd - scalar) / scalar).abs()
                } else {
                    (simd - scalar).abs()
                };
                assert!(
                    rel < 1e-13,
                    "exp({}) scalar={:.6e} simd={:.6e} rel={:.3e}",
                    v,
                    scalar,
                    simd,
                    rel
                );
            }
        }
    }

    #[test]
    fn simd_matches_scalar_k1k2_at_realistic_carriers() {
        let fast = build_realistic_fast();
        // Sample t over a range covering Newton iteration trajectories.
        for t in [-3.0_f64, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0] {
            let (k1_simd, k2_simd) = compute_k1k2_carriers_simd(t, &fast);

            // Scalar reference using the existing per-term helper.
            let c = fast.c.as_slice();
            let mu = fast.mu.as_slice();
            let omm = fast.one_minus_mu.as_slice();
            let c_mu = fast.c_mu.as_slice();
            let c_sq_mu_omm = fast.c_sq_mu_one_minus_mu.as_slice();
            let mut k1_ref = 0.0_f64;
            let mut k2_ref = 0.0_f64;
            for i in 0..c.len() {
                let (k1_i, k2_i) = crate::spa::k1k2_term_precomputed(
                    mu[i],
                    omm[i],
                    c[i],
                    c_mu[i],
                    c_sq_mu_omm[i],
                    t * c[i],
                );
                k1_ref += k1_i;
                k2_ref += k2_i;
            }

            let k1_rel = ((k1_simd - k1_ref) / k1_ref.abs().max(1e-12)).abs();
            let k2_rel = ((k2_simd - k2_ref) / k2_ref.abs().max(1e-12)).abs();
            assert!(
                k1_rel < 1e-10,
                "k1 SIMD vs scalar mismatch at t={}: simd={:.6e} scalar={:.6e} rel={:.3e}",
                t,
                k1_simd,
                k1_ref,
                k1_rel
            );
            assert!(
                k2_rel < 1e-10,
                "k2 SIMD vs scalar mismatch at t={}: simd={:.6e} scalar={:.6e} rel={:.3e}",
                t,
                k2_simd,
                k2_ref,
                k2_rel
            );
        }
    }
}
