//! Two-sided Fisher's exact test on a 2x2 contingency table.
//!
//! Homed here rather than in a subcommand crate because two consumers need it
//! and they are siblings: the GWAS score path reports a Fisher p for
//! binary-trait variants, and the pheno-assoc engine screens binary-on-binary
//! pairs before fitting. A pheno -> gwas dependency edge would violate the
//! layering in `crates/AGENTS.md`; both crates already depend on this one.
//!
//! A Fisher p on a 2x2 table is a distribution helper in the same sense as
//! [`crate::stats`]: pure, dependency-light, no genotype coupling, no I/O.
//!
//! # Two entry points, one kernel
//!
//! [`fast_fisher_exact_p_value`] takes four `i32` cells and **panics** on a
//! table that cannot exist. That is the historical signature, kept because the
//! GWAS call sites construct their cells from validated allele counts and
//! changing them is not this module's business.
//!
//! [`fisher_exact_two_sided`] takes a [`ContingencyCounts`], which cannot be
//! constructed out of range, and is therefore **total**. New callers should use
//! it: the pheno-assoc gate runs inside a rayon worker, where a panic poisons
//! the whole run rather than failing one pair.
//!
//! Both doors call the same [`mln_test2t`], so equal tables give bit-identical
//! answers -- pinned by
//! `the_validated_and_legacy_entry_points_agree_bit_for_bit`.
//!
//! Portions of this module are derived from fast-fisher (https://github.com/MrTomRod/fast-fisher).
//! Copyright (c) 2022 Thomas Roder.
//! Licensed under the MIT License; see THIRD_PARTY_NOTICES.md at the repository root.

// Lanczos log-gamma; last subtract term is the published coefficient (see e.g. NR / historical Fortran sources).
// Spellings like `5.58106146679532777` vs `5.581061466795328` parse to the same `f64` bits; we keep the longer form for audit trail.
#[allow(clippy::excessive_precision)]
fn lgamma(z: i32) -> f64 {
    let mut x = 0.1659470187408462e-06 / (z + 7) as f64;
    x += 0.9934937113930748e-05 / (z + 6) as f64;
    x -= 0.1385710331296526 / (z + 5) as f64;
    x += 12.50734324009056 / (z + 4) as f64;
    x -= 176.6150291498386 / (z + 3) as f64;
    x += 771.3234287757674 / (z + 2) as f64;
    x -= 1259.139216722289 / (z + 1) as f64;
    x += 676.5203681218835 / z as f64;
    x += 0.9999999999995183;

    x.ln() - 5.58106146679532777 - z as f64 + (z as f64 - 0.5) * (z as f64 + 6.5).ln()
}

/// Sums four log-gamma terms in sorted order so that equal multisets produce
/// bit-identical `f64` results regardless of input order. This is the
/// invariant `mln_test2t` relies on when comparing `pa` against `pi`: when
/// `i` is the hypergeometric mirror of `a`, the four log-gamma values are
/// the same set in a different order, and the strict ordering must hold.
#[inline]
fn lgamma_sum4(mut t: [f64; 4]) -> f64 {
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    t[0] + t[1] + t[2] + t[3]
}

#[inline]
fn pi_at(i: i32, ab: i32, ac: i32, abcd: i32) -> f64 {
    lgamma_sum4([
        lgamma(i + 1),
        lgamma(ab - i + 1),
        lgamma(ac - i + 1),
        lgamma(abcd - ab - ac + i + 1),
    ])
}

fn mln_test2t(a: i32, ab: i32, ac: i32, abcd: i32) -> f64 {
    if a < 0 || a > ab || a > ac || ab + ac > abcd + a || abcd < 0 {
        panic!("Invalid contingency table");
    }
    let a_min = 0.max(ab + ac - abcd);
    let a_max = ab.min(ac);
    if a_min == a_max {
        return 0.0;
    }
    let p0 = lgamma(ab + 1) + lgamma(ac + 1) + lgamma(abcd - ac + 1) + lgamma(abcd - ab + 1)
        - lgamma(abcd + 1);
    let pa = pi_at(a, ab, ac, abcd);
    let mut st = 1.0;
    if (ab as i64) * (ac as i64) < a as i64 * abcd as i64 {
        for i in ((a_min as usize)..(a as usize)).rev() {
            let pi = pi_at(i as i32, ab, ac, abcd);
            if pi < pa {
                continue;
            }
            let st_new = st + (pa - pi).exp();
            if st_new == st {
                break;
            }
            st = st_new;
        }
        for i in (a + 1)..=a_max {
            let pi = pi_at(i, ab, ac, abcd);
            let st_new = st + (pa - pi).exp();
            if st_new == st {
                break;
            }
            st = st_new;
        }
    } else {
        for i in ((a_min as usize)..(a as usize)).rev() {
            let pi = pi_at(i as i32, ab, ac, abcd);
            let st_new = st + (pa - pi).exp();
            if st_new == st {
                break;
            }
            st = st_new;
        }
        for i in (a + 1).max(((ab as i64) * (ac as i64) / (abcd as i64)) as i32)..=a_max {
            let pi = pi_at(i, ab, ac, abcd);
            if pi < pa {
                continue;
            }
            let st_new = st + (pa - pi).exp();
            if st_new == st {
                break;
            }
            st = st_new;
        }
    }
    (pa - p0 - st.ln()).max(0.0)
}

/// Computes fast Fisher's Exact Test P-value
///
/// # Panics
///
/// On a table that cannot exist (a negative cell, or margins exceeding the
/// total). Prefer [`fisher_exact_two_sided`], which cannot be handed one.
pub fn fast_fisher_exact_p_value(a: i32, b: i32, c: i32, d: i32) -> f64 {
    (-(mln_test2t(a, a + b, a + c, a + b + c + d))).exp()
}

/// Cell counts of a 2x2 table, validated at construction.
///
/// Exists so [`fisher_exact_two_sided`] can be total. The kernel panics on an
/// impossible table, and while that is unreachable from four non-negative cells
/// (the guard `ab + ac > abcd + a` reduces to `0 > d`), "unreachable by
/// argument" and "unreachable by construction" are different guarantees to a
/// caller running inside a rayon worker, where one panic poisons the run.
///
/// Named fields rather than a `[u32; 4]`: the kernel's argument order is
/// `(a, a+b, a+c, total)` rather than the four cells, so an array here would
/// invite a transposition at exactly the call that is hardest to eyeball.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContingencyCounts {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
}

impl ContingencyCounts {
    /// A validated table, or `None` when any cell exceeds [`i32::MAX`].
    ///
    /// The bound is `i32::MAX` per *cell* rather than on the total: the kernel
    /// works in `i32` and forms `a + b + c + d`, so it is the sum that must not
    /// overflow. Four cells each within `i32::MAX` can still sum past it, so the
    /// total is checked too.
    pub fn new(a: u32, b: u32, c: u32, d: u32) -> Option<Self> {
        let total = u64::from(a) + u64::from(b) + u64::from(c) + u64::from(d);
        if total > i32::MAX as u64 {
            return None;
        }
        Some(Self { a, b, c, d })
    }

    /// The kernel's argument tuple `(a, a+b, a+c, total)`.
    ///
    /// Private and shared by both consumers below so the two cannot disagree
    /// about the marginal arithmetic.
    #[inline]
    fn kernel_args(self) -> (i32, i32, i32, i32) {
        let a = self.a as i32;
        let b = self.b as i32;
        let c = self.c as i32;
        let d = self.d as i32;
        (a, a + b, a + c, a + b + c + d)
    }
}

/// Two-sided Fisher exact p on a validated table. Total: never panics.
///
/// Bit-identical to [`fast_fisher_exact_p_value`] on the same cells.
pub fn fisher_exact_two_sided(counts: ContingencyCounts) -> f64 {
    let (a, ab, ac, abcd) = counts.kernel_args();
    (-(mln_test2t(a, ab, ac, abcd))).exp()
}

/// `-log10` of the two-sided Fisher p, from the kernel's `-ln p`.
///
/// Total, and finite where [`fisher_exact_two_sided`] underflows to 0. A
/// single-point support (`-ln p = 0`) returns `+0.0`.
pub fn fisher_exact_two_sided_neg_log10_p(counts: ContingencyCounts) -> f64 {
    let (a, ab, ac, abcd) = counts.kernel_args();
    mln_test2t(a, ab, ac, abcd) / std::f64::consts::LN_10
}

/// Size of the hypergeometric support, `a_max - a_min`, which bounds the
/// kernel's loop count.
///
/// The kernel's cost is not a constant per table: it walks the support, so it
/// scales with the margins. Measured 222 iterations at n=1,000 and ~2,524 at
/// n=450,939, worst observed ~6,300 at production margins. Exposed so a caller
/// on a hot path can *measure* that cost and decide from data whether a bypass
/// is warranted, rather than assuming a per-table constant.
pub fn fisher_support_size(counts: ContingencyCounts) -> u32 {
    let (_, ab, ac, abcd) = counts.kernel_args();
    let a_min = 0.max(ab + ac - abcd);
    let a_max = ab.min(ac);
    // Non-negative: `a_max >= a_min` for any table reachable from
    // `ContingencyCounts` (a_min is either 0 or `ab + ac - abcd`, and both are
    // bounded above by `min(ab, ac)` when every cell is non-negative).
    (a_max - a_min).max(0) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `lgamma` must agree with a non-Lanczos reference across the integer
    /// arguments `mln_test2t` evaluates, so any drift in the static Lanczos
    /// coefficients fails localised here rather than as a downstream
    /// Fisher's exact p-value mismatch.
    #[test]
    fn lgamma_lanczos_matches_reference() {
        let mut max_err = 0.0_f64;
        let mut max_arg = 1;
        for z in 1..=200i32 {
            let ours = lgamma(z);
            let reference = libm::lgamma(z as f64);
            let err = (ours - reference).abs();
            if err > max_err {
                max_err = err;
                max_arg = z;
            }
        }
        assert!(
            max_err < 1e-10,
            "Lanczos lgamma diverges from libm reference: max abs err = {max_err:.3e} at z = {max_arg}"
        );
    }

    /// The load-bearing invariant of the whole kernel, and otherwise untested.
    ///
    /// `mln_test2t` compares `pa` against `pi` with a **strict** `<`. When `i` is
    /// the hypergeometric mirror of `a` the four log-gamma terms are the same
    /// multiset in a different order, so if summation order changed the result by
    /// even one ULP the mirror term would land on the wrong side of that
    /// comparison and be counted or skipped inconsistently. `lgamma_sum4` sorts
    /// to make the sum order-independent; this pins that it actually is, over
    /// every one of the 24 permutations rather than a sampled few.
    #[test]
    fn summing_the_four_log_gamma_terms_out_of_order_gives_a_bit_identical_result() {
        // Deliberately spread over several magnitudes: a sorted sum only differs
        // from an unsorted one when the terms are unequal enough for the
        // accumulator to lose low bits.
        let terms = [lgamma(1), lgamma(7), lgamma(53), lgamma(211)];
        let expected = lgamma_sum4(terms).to_bits();

        let mut permutations = 0;
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    for l in 0..4 {
                        if [i, j, k, l]
                            .iter()
                            .collect::<std::collections::HashSet<_>>()
                            .len()
                            != 4
                        {
                            continue;
                        }
                        permutations += 1;
                        let permuted = [terms[i], terms[j], terms[k], terms[l]];
                        assert_eq!(
                            lgamma_sum4(permuted).to_bits(),
                            expected,
                            "permutation ({i},{j},{k},{l}) changed the sum; the \
                             hypergeometric mirror comparison in mln_test2t would \
                             then be order-dependent"
                        );
                    }
                }
            }
        }
        assert_eq!(permutations, 24, "every permutation must be covered");
    }

    /// The validated door exists for totality, not for a different answer. Any
    /// divergence would mean a run's Fisher p depends on which entry point the
    /// caller happened to use.
    #[test]
    fn the_validated_and_legacy_entry_points_agree_bit_for_bit() {
        let tables = [
            (5u32, 10u32, 8u32, 12u32),
            (2, 18, 3, 25),
            (0, 20, 1, 24),
            (15, 5, 12, 8),
            (1, 19, 0, 30),
            (100, 100, 50, 900),
            (0, 3, 213_377, 237_562),
            (50, 0, 100, 900),
        ];
        for (a, b, c, d) in tables {
            let counts = ContingencyCounts::new(a, b, c, d).expect("in range");
            let validated = fisher_exact_two_sided(counts);
            let legacy = fast_fisher_exact_p_value(a as i32, b as i32, c as i32, d as i32);
            assert_eq!(
                validated.to_bits(),
                legacy.to_bits(),
                "({a},{b},{c},{d}): the two doors must not disagree"
            );
        }
    }

    /// The reason [`ContingencyCounts`] exists. The kernel's invalid-table guard
    /// reduces to `0 > d` for non-negative cells, so it should be unreachable --
    /// but the point of the type is that this is checkable rather than argued.
    /// Swept over a deterministic spread of shapes including every
    /// zero-cell combination.
    #[test]
    fn every_table_reachable_from_u32_cell_counts_avoids_the_invalid_table_panic() {
        let values = [0u32, 1, 2, 7, 50, 1_000, 65_536];
        let mut checked = 0;
        for &a in &values {
            for &b in &values {
                for &c in &values {
                    for &d in &values {
                        let counts =
                            ContingencyCounts::new(a, b, c, d).expect("all values are in range");
                        let p = fisher_exact_two_sided(counts);
                        assert!(
                            (0.0..=1.0).contains(&p),
                            "({a},{b},{c},{d}) produced a non-probability: {p}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, values.len().pow(4));
    }

    /// A constant axis empties a whole margin, which collapses the
    /// hypergeometric support to a single point (`a_min == a_max`). The kernel
    /// returns `0.0` there and the p-value is therefore **exactly** `1.0`.
    ///
    /// Pinned because a downstream screen that gates on `fisher_p >= threshold`
    /// would otherwise silently capture every constant-axis pair -- `1.0` is
    /// `>=` any threshold -- and replace a specific degeneracy diagnosis with a
    /// vaguer "screened" one.
    #[test]
    fn a_table_with_a_constant_axis_returns_exactly_one_rather_than_panicking() {
        let degenerate = [
            (0u32, 100u32, 0u32, 900u32), // no response cases
            (0, 0, 100, 900),             // no predictor cases
            (100, 900, 0, 0),             // no predictor controls
            (0, 0, 0, 100),               // a single populated cell
        ];
        for (a, b, c, d) in degenerate {
            let counts = ContingencyCounts::new(a, b, c, d).expect("in range");
            assert_eq!(
                fisher_exact_two_sided(counts),
                1.0,
                "({a},{b},{c},{d}) has an empty margin, so the support is a \
                 single point and p is exactly 1"
            );
        }
    }

    /// The support size is what a caller would cap on, so it must actually bound
    /// the walk. Verified against the kernel's own `a_min`/`a_max` derivation and
    /// against the monotone relationship with the margins that makes it useful:
    /// a bigger cohort at the same proportions means a bigger support.
    #[test]
    fn the_support_size_bounds_the_kernels_loop_count() {
        // A degenerate table has a single-point support.
        let degenerate = ContingencyCounts::new(0, 100, 0, 900).expect("in range");
        assert_eq!(fisher_support_size(degenerate), 0);

        // `a_max - a_min` where a_min = max(0, ab + ac - abcd) and
        // a_max = min(ab, ac). For (5, 10, 8, 12): ab = 15, ac = 13, abcd = 35,
        // so a_min = 0 and a_max = 13.
        let small = ContingencyCounts::new(5, 10, 8, 12).expect("in range");
        assert_eq!(fisher_support_size(small), 13);

        // Growing the cohort at fixed proportions grows the support, which is why
        // per-table cost is not a constant.
        let mut previous = 0;
        for scale in [1u32, 10, 100, 1_000] {
            let counts = ContingencyCounts::new(22 * scale, 78 * scale, 26 * scale, 874 * scale)
                .expect("in range");
            let support = fisher_support_size(counts);
            assert!(
                support > previous,
                "support must grow with the margins (scale {scale}: {support} <= {previous})"
            );
            previous = support;
        }
    }

    /// The observed cell is at `a_max`, so the two-sided sum is one term.
    /// The literal is scipy `hypergeom.logpmf`; `fast_fisher_exact_p_value`
    /// underflows to 0 here, which is the row the log-space variant exists for.
    #[test]
    fn fisher_neg_log10_is_finite_where_p_underflows() {
        let counts = ContingencyCounts::new(500, 19_500, 0, 400_000).expect("in range");
        assert_eq!(
            fast_fisher_exact_p_value(500, 19_500, 0, 400_000),
            0.0,
            "this fixture must underflow, or the test guards nothing"
        );
        let got = fisher_exact_two_sided_neg_log10_p(counts);
        let expected = 663.7123498248532;
        let rel = (got - expected).abs() / expected;
        assert!(
            rel <= 1e-10,
            "underflowed table: got {got}, expected {expected}, rel {rel:e}"
        );

        let representable = ContingencyCounts::new(200, 19_800, 0, 400_000).expect("in range");
        let p = fast_fisher_exact_p_value(200, 19_800, 0, 400_000);
        assert!(p > 0.0, "the control table must still be representable");
        let from_p = -p.log10();
        let from_kernel = fisher_exact_two_sided_neg_log10_p(representable);
        let expected_control = 264.8568454294502;
        assert!(
            (from_kernel - expected_control).abs() / expected_control <= 1e-10,
            "control literal: got {from_kernel}, expected {expected_control}"
        );
        assert!(
            (from_kernel - from_p).abs() <= 1e-12 * from_p.abs().max(1.0),
            "representable control must equal -log10(p): kernel {from_kernel}, -log10(p) {from_p}"
        );
    }

    /// A cell count past what the `i32` kernel can represent must be refused at
    /// construction rather than wrapping into a negative cell, which is the one
    /// way the panic guard could actually be reached.
    #[test]
    fn a_table_too_large_for_the_i32_kernel_is_refused_at_construction() {
        assert!(ContingencyCounts::new(u32::MAX, 0, 0, 0).is_none());
        // Four individually-representable cells whose total overflows.
        let half = i32::MAX as u32 / 2;
        assert!(ContingencyCounts::new(half, half, half, half).is_none());
        // Exactly at the boundary is accepted.
        assert!(ContingencyCounts::new(i32::MAX as u32, 0, 0, 0).is_some());
    }
}
