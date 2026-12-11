//! f64 r² / D' plumbing over packed-plane integer counts.
//!
//! Verbatim consumers of the shared `roaring_bit_counts` helpers. The
//! integer kernels stay in the parent module.

use super::{dense_counts, dense_counts9, PackedPlanes};

// =====================================================================
// f64 plumbing — verbatim from calculate_r2_cached / calculate_ld_metrics
// =====================================================================

/// Compute r² from packed planes (missing-free fast path).
///
/// Output is bit-for-bit identical to
/// [`empiroar_core::roaring_bit_counts::calculate_r2_cached`] on missing-free
/// inputs: the four `(hh, ha, ah, aa)` integers we produce are exactly
/// what `and_cardinality` would compute on the same bitmaps, and the
/// downstream f64 ops are the *same* shared helper
/// (`roaring_bit_counts::r2_from_counts`) every other LD kernel calls.
///
/// Caller is responsible for verifying `m1 == 0 && m2 == 0`; the wrapper
/// in [`empiroar_core::roaring_bit_counts`] does this dispatch. For has-missing
/// pairs, see [`calculate_r2_dense_missing`].
#[allow(non_snake_case)]
pub fn calculate_r2_dense(
    p1: &PackedPlanes,
    h1: u64,
    a1: u64,
    p2: &PackedPlanes,
    h2: u64,
    a2: u64,
    total_samples: u32,
) -> f64 {
    let n_valid = total_samples as u64;
    if n_valid < 2 {
        return 0.0;
    }
    let (hh, ha, ah, aa) = dense_counts(p1, p2);
    empiroar_core::roaring_bit_counts::r2_from_counts(empiroar_core::roaring_bit_counts::LdCounts {
        n_valid,
        h1_v: h1,
        a1_v: a1,
        h2_v: h2,
        a2_v: a2,
        hh,
        ha,
        ah,
        aa,
    })
}

/// Compute r² from packed planes when at least one side carries
/// missing genotypes (fused 9-term fast path).
///
/// All nine integer terms — the four genotype cross-counts
/// `(hh, ha, ah, aa)` and the five missingness terms (`m12`,
/// `het1 & miss2`, `alt1 & miss2`, `het2 & miss1`, `alt2 & miss1`) —
/// are produced in a single fused popcount-AND pass over the six planes
/// via [`dense_counts9`]. This is a fixed O(N/64) cost, independent of
/// carrier density and missing rate, and replaces the five per-pair
/// croaring intersections that dominated cost in the realistic
/// 0.5-5% WGS missing range (where `missings` is an expensive croaring
/// array container).
///
/// Output is bit-for-bit identical to the has-missing branch of
/// [`empiroar_core::roaring_bit_counts::calculate_r2_cached`]: every integer
/// term equals the corresponding `and_cardinality`, and the f64
/// plumbing is the *same* shared helper
/// (`roaring_bit_counts::r2_from_counts`). `h1`/`a1`/`m1` (and the
/// `2`-side counts) are the cached per-variant cardinalities.
#[allow(non_snake_case)]
#[allow(clippy::too_many_arguments)]
pub fn calculate_r2_dense_missing(
    p1: &PackedPlanes,
    h1: u64,
    a1: u64,
    m1: u64,
    p2: &PackedPlanes,
    h2: u64,
    a2: u64,
    m2: u64,
    total_samples: u32,
) -> f64 {
    let c = dense_counts9(p1, p2);
    // Inclusion-exclusion: |miss1 ∪ miss2| = m1 + m2 - m12. Collapse the
    // union before subtracting so unsigned arithmetic cannot underflow.
    let union_missing = m1 + m2 - c.m12;
    let n_valid = (total_samples as u64).saturating_sub(union_missing);
    if n_valid < 2 {
        return 0.0;
    }
    empiroar_core::roaring_bit_counts::r2_from_counts(empiroar_core::roaring_bit_counts::LdCounts {
        n_valid,
        h1_v: h1 - c.h1_m2,
        a1_v: a1 - c.a1_m2,
        h2_v: h2 - c.h2_m1,
        a2_v: a2 - c.a2_m1,
        hh: c.hh,
        ha: c.ha,
        ah: c.ah,
        aa: c.aa,
    })
}

/// `(r², D')` companion to [`calculate_r2_dense_missing`].
///
/// Same fused-kernel contract: all nine terms from [`dense_counts9`],
/// fed into the shared `roaring_bit_counts::ld_metrics_from_counts`
/// helper. Bit-identical to the has-missing branch of
/// [`empiroar_core::roaring_bit_counts::calculate_ld_metrics`].
#[allow(non_snake_case)]
#[allow(clippy::too_many_arguments)]
pub fn calculate_ld_metrics_dense_missing(
    p1: &PackedPlanes,
    h1: u64,
    a1: u64,
    m1: u64,
    p2: &PackedPlanes,
    h2: u64,
    a2: u64,
    m2: u64,
    total_samples: u32,
) -> (f64, f64) {
    let c = dense_counts9(p1, p2);
    let union_missing = m1 + m2 - c.m12;
    let n_valid = (total_samples as u64).saturating_sub(union_missing);
    if n_valid < 2 {
        return (0.0, 0.0);
    }
    empiroar_core::roaring_bit_counts::ld_metrics_from_counts(
        empiroar_core::roaring_bit_counts::LdCounts {
            n_valid,
            h1_v: h1 - c.h1_m2,
            a1_v: a1 - c.a1_m2,
            h2_v: h2 - c.h2_m1,
            a2_v: a2 - c.a2_m1,
            hh: c.hh,
            ha: c.ha,
            ah: c.ah,
            aa: c.aa,
        },
    )
}

/// Compute `(r², D')` from packed planes (missing-free fast path).
///
/// Output is bit-for-bit identical to
/// [`empiroar_core::roaring_bit_counts::calculate_ld_metrics`] on missing-free
/// inputs (shared `ld_metrics_from_counts` helper). See
/// [`calculate_ld_metrics_dense_missing`] for the has-missing variant.
#[allow(non_snake_case)]
pub fn calculate_ld_metrics_dense(
    p1: &PackedPlanes,
    h1: u64,
    a1: u64,
    p2: &PackedPlanes,
    h2: u64,
    a2: u64,
    total_samples: u32,
) -> (f64, f64) {
    let n_valid = total_samples as u64;
    if n_valid < 2 {
        return (0.0, 0.0);
    }
    let (hh, ha, ah, aa) = dense_counts(p1, p2);
    empiroar_core::roaring_bit_counts::ld_metrics_from_counts(
        empiroar_core::roaring_bit_counts::LdCounts {
            n_valid,
            h1_v: h1,
            a1_v: a1,
            h2_v: h2,
            a2_v: a2,
            hh,
            ha,
            ah,
            aa,
        },
    )
}

/// Signed variant of [`calculate_ld_metrics_dense_missing`]: also returns the
/// composite-LD direction ([`empiroar_core::roaring_bit_counts::LdSign`]). The
/// `(r², D')` pair is bit-identical to the unsigned function.
#[allow(non_snake_case)]
#[allow(clippy::too_many_arguments)]
pub fn calculate_ld_metrics_signed_dense_missing(
    p1: &PackedPlanes,
    h1: u64,
    a1: u64,
    m1: u64,
    p2: &PackedPlanes,
    h2: u64,
    a2: u64,
    m2: u64,
    total_samples: u32,
) -> (f64, f64, empiroar_core::roaring_bit_counts::LdSign) {
    let c = dense_counts9(p1, p2);
    let union_missing = m1 + m2 - c.m12;
    let n_valid = (total_samples as u64).saturating_sub(union_missing);
    if n_valid < 2 {
        return (0.0, 0.0, empiroar_core::roaring_bit_counts::LdSign::Zero);
    }
    empiroar_core::roaring_bit_counts::ld_metrics_signed_from_counts(
        empiroar_core::roaring_bit_counts::LdCounts {
            n_valid,
            h1_v: h1 - c.h1_m2,
            a1_v: a1 - c.a1_m2,
            h2_v: h2 - c.h2_m1,
            a2_v: a2 - c.a2_m1,
            hh: c.hh,
            ha: c.ha,
            ah: c.ah,
            aa: c.aa,
        },
    )
}

/// Signed variant of [`calculate_ld_metrics_dense`]: also returns the
/// composite-LD direction ([`empiroar_core::roaring_bit_counts::LdSign`]). The
/// `(r², D')` pair is bit-identical to the unsigned function.
#[allow(non_snake_case)]
pub fn calculate_ld_metrics_signed_dense(
    p1: &PackedPlanes,
    h1: u64,
    a1: u64,
    p2: &PackedPlanes,
    h2: u64,
    a2: u64,
    total_samples: u32,
) -> (f64, f64, empiroar_core::roaring_bit_counts::LdSign) {
    let n_valid = total_samples as u64;
    if n_valid < 2 {
        return (0.0, 0.0, empiroar_core::roaring_bit_counts::LdSign::Zero);
    }
    let (hh, ha, ah, aa) = dense_counts(p1, p2);
    empiroar_core::roaring_bit_counts::ld_metrics_signed_from_counts(
        empiroar_core::roaring_bit_counts::LdCounts {
            n_valid,
            h1_v: h1,
            a1_v: a1,
            h2_v: h2,
            a2_v: a2,
            hh,
            ha,
            ah,
            aa,
        },
    )
}
