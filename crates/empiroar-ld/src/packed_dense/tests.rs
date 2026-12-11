//! Bit-equality guard between the packed-plane dense kernel and the
//! canonical croaring kernel.
//!
//! Three layers:
//!  - Per-kernel parity: scalar / NEON (aarch64) / AVX2 (x86_64
//!    when detected) must all produce identical
//!    `(hh, ha, ah, aa)`.
//!  - r² bit-equality vs [`empiroar_core::roaring_bit_counts::calculate_r2_cached`].
//!  - `(r², D')` bit-equality vs
//!    [`empiroar_core::roaring_bit_counts::calculate_ld_metrics`].
//!
//! Coverage spans density classes (dense×dense, dense×sparse,
//! sparse×sparse, medium×medium), tail-word corners
//! (N near multiples of 64/128/256/512), degenerate variants
//! (constant; self-pair; disjoint), and a deterministic randomized
//! sweep across many `(N, het_p, alt_p)` triples.

use super::*;
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::roaring_bit_counts::{calculate_ld_metrics, calculate_r2_cached};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn build_genotype(hets: &[u32], alts: &[u32]) -> ETXRoaringGenotype {
    let mut h = Bitmap::new();
    let mut a = Bitmap::new();
    for &s in hets {
        h.add(s);
    }
    for &s in alts {
        a.add(s);
    }
    let mut g = ETXRoaringGenotype::new("v".to_string());
    g.hets = h;
    g.encoded_homs = a;
    g
}

fn random_carriers(total: u32, het_p: f64, alt_p: f64, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut hets = Vec::new();
    let mut alts = Vec::new();
    for s in 0..total {
        let r: f64 = rng.gen();
        if r < alt_p {
            alts.push(s);
        } else if r < alt_p + het_p {
            hets.push(s);
        }
    }
    (hets, alts)
}

/// Sample disjoint (hets, alts, missings) sets from independent
/// per-sample probabilities. Used by the missing-aware tests to
/// drive the hybrid kernel against the canonical croaring slow
/// path. `het_p + alt_p + miss_p` must be `<= 1`.
fn random_carriers_with_miss(
    total: u32,
    het_p: f64,
    alt_p: f64,
    miss_p: f64,
    seed: u64,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    assert!(het_p + alt_p + miss_p <= 1.0 + 1e-9);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut hets = Vec::new();
    let mut alts = Vec::new();
    let mut miss = Vec::new();
    for s in 0..total {
        let r: f64 = rng.gen();
        if r < miss_p {
            miss.push(s);
        } else if r < miss_p + alt_p {
            alts.push(s);
        } else if r < miss_p + alt_p + het_p {
            hets.push(s);
        }
    }
    (hets, alts, miss)
}

fn build_genotype_with_miss(hets: &[u32], alts: &[u32], miss: &[u32]) -> ETXRoaringGenotype {
    let mut h = Bitmap::new();
    let mut a = Bitmap::new();
    let mut m = Bitmap::new();
    for &s in hets {
        h.add(s);
    }
    for &s in alts {
        a.add(s);
    }
    for &s in miss {
        m.add(s);
    }
    let mut g = ETXRoaringGenotype::new("v".to_string());
    g.hets = h;
    g.encoded_homs = a;
    g.missings = m;
    g
}

fn bits_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// Croaring oracle for the four cross-counts so we can compare
/// integers (not just the final r²) — much easier to debug a count
/// mismatch than a downstream float drift.
fn croaring_counts(a: &ETXRoaringGenotype, b: &ETXRoaringGenotype) -> (u64, u64, u64, u64) {
    let hh = a.hets.and_cardinality(&b.hets);
    let ha = a.hets.and_cardinality(&b.encoded_homs);
    let ah = a.encoded_homs.and_cardinality(&b.hets);
    let aa = a.encoded_homs.and_cardinality(&b.encoded_homs);
    (hh, ha, ah, aa)
}

// ---------------- Per-kernel parity ----------------

/// Scalar kernel exactly matches the croaring oracle.
#[test]
fn scalar_counts_match_croaring() {
    for &(n, hp, ap, seed) in &[
        (1_024u32, 0.375, 0.0625, 0xA1),
        (1_024, 0.001, 0.0, 0x5A),
        (2_048, 0.05, 0.005, 0xBE),
        (10_000, 0.20, 0.10, 0xC0),
    ] {
        let (h1, a1) = random_carriers(n, hp, ap, seed);
        let (h2, a2) = random_carriers(n, hp, ap, seed ^ 0xDEAD);
        let g1 = build_genotype(&h1, &a1);
        let g2 = build_genotype(&h2, &a2);
        let want = croaring_counts(&g1, &g2);
        let p1 = pack(&g1, n);
        let p2 = pack(&g2, n);
        let got = dense_counts_scalar(&p1, &p2);
        assert_eq!(want, got, "n={n} hp={hp} ap={ap} seed={seed:#x}");
    }
}

/// SIMD kernels (NEON on aarch64, AVX2 on x86_64) match scalar
/// across every density class and tail-word corner.
#[test]
fn simd_kernel_matches_scalar() {
    let ns = [
        64u32, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2049, 4097,
    ];
    let mixes = [
        (0.375, 0.0625, 0xD0),
        (0.001, 0.0, 0x5A),
        (0.05, 0.005, 0xBE),
        (0.5, 0.4, 0xFF),
    ];
    for &n in &ns {
        for &(hp, ap, seed) in &mixes {
            let (h1, a1) = random_carriers(n, hp, ap, seed);
            let (h2, a2) = random_carriers(n, hp, ap, seed ^ 0xDEAD);
            let g1 = build_genotype(&h1, &a1);
            let g2 = build_genotype(&h2, &a2);
            let p1 = pack(&g1, n);
            let p2 = pack(&g2, n);
            let scalar = dense_counts_scalar(&p1, &p2);

            #[cfg(target_arch = "aarch64")]
            {
                let neon = dense_counts_neon_safe(&p1, &p2);
                assert_eq!(scalar, neon, "NEON != scalar at n={n} hp={hp} ap={ap}");
            }
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    let avx2 = dense_counts_avx2_safe(&p1, &p2);
                    assert_eq!(scalar, avx2, "AVX2 != scalar at n={n} hp={hp} ap={ap}");
                }
            }

            // The dispatcher must match scalar (or, by transitivity,
            // the SIMD backend whose path it took).
            let dispatched = dense_counts(&p1, &p2);
            assert_eq!(scalar, dispatched, "dispatcher != scalar at n={n}");
        }
    }
}

/// 9-term SIMD kernels (NEON on aarch64, AVX2 on x86_64) match the
/// scalar 9-term across density × missing classes and tail-word /
/// 256-byte-batch boundaries. This is the per-backend guard for the
/// has-missing kernel (the r²-level checks live in the hybrid tests).
#[test]
fn simd_kernel9_matches_scalar() {
    // Cover 32-byte chunk tails (0..=3 trailing u64), the 256-byte
    // BATCH=8 boundary (~2048 bits), and just-over boundaries.
    let ns = [
        64u32, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049,
        4096, 4097,
    ];
    // (het_p, alt_p, miss_p, seed): include sparse, dense, and a range
    // of missing rates so every plane combination is non-trivial.
    let mixes = [
        (0.375, 0.0625, 0.02, 0xD0),
        (0.001, 0.0, 0.05, 0x5A),
        (0.05, 0.005, 0.20, 0xBE),
        (0.30, 0.10, 0.00, 0xFF),
    ];
    for &n in &ns {
        for &(hp, ap, mp, seed) in &mixes {
            let (h1, a1, m1) = random_carriers_with_miss(n, hp, ap, mp, seed);
            let (h2, a2, m2) = random_carriers_with_miss(n, hp, ap, mp, seed ^ 0xDEAD);
            let g1 = build_genotype_with_miss(&h1, &a1, &m1);
            let g2 = build_genotype_with_miss(&h2, &a2, &m2);
            let p1 = pack(&g1, n);
            let p2 = pack(&g2, n);
            let scalar = dense_counts9_scalar(&p1, &p2);

            #[cfg(target_arch = "aarch64")]
            {
                let neon = dense_counts9_neon_safe(&p1, &p2);
                assert_eq!(
                    scalar, neon,
                    "NEON9 != scalar at n={n} hp={hp} ap={ap} mp={mp}"
                );
            }
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    let avx2 = dense_counts9_avx2_safe(&p1, &p2);
                    assert_eq!(
                        scalar, avx2,
                        "AVX2-9 != scalar at n={n} hp={hp} ap={ap} mp={mp}"
                    );
                }
            }

            let dispatched = dense_counts9(&p1, &p2);
            assert_eq!(scalar, dispatched, "dispatcher9 != scalar at n={n}");
        }
    }
}

// ---------------- r² bit-equality vs canonical kernel ----------------

#[test]
fn r2_bit_identical_dense_dense() {
    let n = 4_096u32;
    let (h1, a1) = random_carriers(n, 0.375, 0.0625, 0xD0);
    let (h2, a2) = random_carriers(n, 0.375, 0.0625, 0xD1);
    let g1 = build_genotype(&h1, &a1);
    let g2 = build_genotype(&h2, &a2);
    let p1 = pack(&g1, n);
    let p2 = pack(&g2, n);
    let h1c = g1.hets.cardinality();
    let a1c = g1.encoded_homs.cardinality();
    let h2c = g2.hets.cardinality();
    let a2c = g2.encoded_homs.cardinality();
    let want = calculate_r2_cached(&g1, h1c, a1c, 0, &g2, h2c, a2c, 0, n);
    let got = calculate_r2_dense(&p1, h1c, a1c, &p2, h2c, a2c, n);
    assert!(bits_eq(want, got), "want={want} got={got}");
}

/// Same r² parity check across density classes and tail boundaries.
#[test]
fn r2_bit_identical_sweep() {
    let cases = [
        (256u32, 0.375, 0.0625, 0xA),
        (1024, 0.05, 0.005, 0xB),
        (1024, 0.001, 0.0, 0xC),
        (2049, 0.4, 0.1, 0xD),  // tail word
        (4097, 0.2, 0.05, 0xE), // tail word
    ];
    for &(n, hp, ap, s) in &cases {
        let (h1, a1) = random_carriers(n, hp, ap, s);
        let (h2, a2) = random_carriers(n, hp, ap, s ^ 0x55);
        let g1 = build_genotype(&h1, &a1);
        let g2 = build_genotype(&h2, &a2);
        let p1 = pack(&g1, n);
        let p2 = pack(&g2, n);
        let h1c = g1.hets.cardinality();
        let a1c = g1.encoded_homs.cardinality();
        let h2c = g2.hets.cardinality();
        let a2c = g2.encoded_homs.cardinality();
        let want = calculate_r2_cached(&g1, h1c, a1c, 0, &g2, h2c, a2c, 0, n);
        let got = calculate_r2_dense(&p1, h1c, a1c, &p2, h2c, a2c, n);
        assert!(
            bits_eq(want, got),
            "case n={n} hp={hp} ap={ap}: want={want} got={got}"
        );
    }
}

/// r² for the constant-variant case (both kernels short-circuit to
/// 0.0 via the `denom == 0` guard).
#[test]
fn r2_bit_identical_constant_variant() {
    let n = 1024u32;
    let g_const = build_genotype(&[], &[]);
    let (h2, a2) = random_carriers(n, 0.3, 0.05, 0xFE);
    let g2 = build_genotype(&h2, &a2);
    let p_const = pack(&g_const, n);
    let p2 = pack(&g2, n);
    let want = calculate_r2_cached(
        &g_const,
        0,
        0,
        0,
        &g2,
        h2.len() as u64,
        a2.len() as u64,
        0,
        n,
    );
    let got = calculate_r2_dense(&p_const, 0, 0, &p2, h2.len() as u64, a2.len() as u64, n);
    assert!(bits_eq(want, got));
    assert_eq!(got, 0.0);
}

/// r² for the self-pair (perfect correlation, r² = 1.0).
#[test]
fn r2_bit_identical_self_pair() {
    let n = 1024u32;
    let (h, a) = random_carriers(n, 0.3, 0.05, 0xAA);
    let g = build_genotype(&h, &a);
    let p = pack(&g, n);
    let hc = g.hets.cardinality();
    let ac = g.encoded_homs.cardinality();
    let want = calculate_r2_cached(&g, hc, ac, 0, &g, hc, ac, 0, n);
    let got = calculate_r2_dense(&p, hc, ac, &p, hc, ac, n);
    assert!(bits_eq(want, got));
    assert!((got - 1.0).abs() < 1e-12);
}

/// r² for a disjoint pair (no shared carriers).
#[test]
fn r2_bit_identical_disjoint_pair() {
    let n = 256u32;
    // Two completely disjoint carrier sets.
    let h1: Vec<u32> = (0..30).collect();
    let h2: Vec<u32> = (100..130).collect();
    let g1 = build_genotype(&h1, &[]);
    let g2 = build_genotype(&h2, &[]);
    let p1 = pack(&g1, n);
    let p2 = pack(&g2, n);
    let h1c = g1.hets.cardinality();
    let h2c = g2.hets.cardinality();
    let want = calculate_r2_cached(&g1, h1c, 0, 0, &g2, h2c, 0, 0, n);
    let got = calculate_r2_dense(&p1, h1c, 0, &p2, h2c, 0, n);
    assert!(bits_eq(want, got));
}

// ---------------- (r², D') bit-equality ----------------

#[test]
fn ld_metrics_bit_identical_sweep() {
    let cases = [
        (256u32, 0.375, 0.0625, 0xA),
        (1024, 0.05, 0.005, 0xB),
        (2049, 0.4, 0.1, 0xC), // tail
    ];
    for &(n, hp, ap, s) in &cases {
        let (h1, a1) = random_carriers(n, hp, ap, s);
        let (h2, a2) = random_carriers(n, hp, ap, s ^ 0xAA);
        let g1 = build_genotype(&h1, &a1);
        let g2 = build_genotype(&h2, &a2);
        let p1 = pack(&g1, n);
        let p2 = pack(&g2, n);
        let h1c = g1.hets.cardinality();
        let a1c = g1.encoded_homs.cardinality();
        let h2c = g2.hets.cardinality();
        let a2c = g2.encoded_homs.cardinality();
        let (want_r2, want_d) = calculate_ld_metrics(&g1, &g2, n);
        let (got_r2, got_d) = calculate_ld_metrics_dense(&p1, h1c, a1c, &p2, h2c, a2c, n);
        assert!(
            bits_eq(want_r2, got_r2),
            "r² mismatch n={n}: want={want_r2} got={got_r2}"
        );
        assert!(
            bits_eq(want_d, got_d),
            "D' mismatch n={n}: want={want_d} got={got_d}"
        );
    }
}

/// D' corner cases mirroring the r² suite: self-pair, disjoint,
/// constant variant, and a tail-word case. The D' component is covered only
/// by the single sweep above.
#[test]
fn ld_metrics_dprime_self_pair_is_one() {
    let n = 1024u32;
    let (h, a) = random_carriers(n, 0.3, 0.05, 0x11);
    let g = build_genotype(&h, &a);
    let p = pack(&g, n);
    let hc = g.hets.cardinality();
    let ac = g.encoded_homs.cardinality();
    let (want_r2, want_d) = calculate_ld_metrics(&g, &g, n);
    let (got_r2, got_d) = calculate_ld_metrics_dense(&p, hc, ac, &p, hc, ac, n);
    assert!(bits_eq(want_r2, got_r2));
    assert!(bits_eq(want_d, got_d));
    // Self-pair is perfect LD: r² == 1 and |D'| == 1.
    assert!((got_r2 - 1.0).abs() < 1e-12);
    assert!((got_d.abs() - 1.0).abs() < 1e-12);
}

#[test]
fn ld_metrics_dprime_disjoint_pair_matches_oracle() {
    let n = 256u32;
    let g1 = build_genotype(&(0..30).collect::<Vec<_>>(), &[]);
    let g2 = build_genotype(&(100..130).collect::<Vec<_>>(), &[]);
    let p1 = pack(&g1, n);
    let p2 = pack(&g2, n);
    let (want_r2, want_d) = calculate_ld_metrics(&g1, &g2, n);
    let (got_r2, got_d) = calculate_ld_metrics_dense(
        &p1,
        g1.hets.cardinality(),
        0,
        &p2,
        g2.hets.cardinality(),
        0,
        n,
    );
    assert!(bits_eq(want_r2, got_r2));
    assert!(bits_eq(want_d, got_d));
}

#[test]
fn ld_metrics_signed_dense_matches_unsigned_and_sign_of_cov() {
    use empiroar_core::roaring_bit_counts::LdSign;
    let n = 512u32;
    // Positive: identical carriers. Negative: disjoint carriers.
    let g_pos_a = build_genotype(&[], &(0..40).collect::<Vec<_>>());
    let g_pos_b = build_genotype(&[], &(0..40).collect::<Vec<_>>());
    let g_neg_b = build_genotype(&[], &(60..100).collect::<Vec<_>>());

    for (gb, want_sign) in [(&g_pos_b, LdSign::Positive), (&g_neg_b, LdSign::Negative)] {
        let (want_r2, want_d) = calculate_ld_metrics(&g_pos_a, gb, n);
        let pa = pack(&g_pos_a, n);
        let pb = pack(gb, n);
        let (r2, d, sign) = calculate_ld_metrics_signed_dense(
            &pa,
            g_pos_a.hets.cardinality(),
            g_pos_a.encoded_homs.cardinality(),
            &pb,
            gb.hets.cardinality(),
            gb.encoded_homs.cardinality(),
            n,
        );
        assert!(bits_eq(want_r2, r2), "signed r2 must match unsigned");
        assert!(bits_eq(want_d, d), "signed dprime must match unsigned");
        assert_eq!(sign, want_sign, "covariance sign mismatch");
    }
}

#[test]
fn ld_metrics_dprime_constant_variant_is_zero() {
    let n = 1024u32;
    let g_const = build_genotype(&[], &[]);
    let (h2, a2) = random_carriers(n, 0.3, 0.05, 0x22);
    let g2 = build_genotype(&h2, &a2);
    let p_const = pack(&g_const, n);
    let p2 = pack(&g2, n);
    let (want_r2, want_d) = calculate_ld_metrics(&g_const, &g2, n);
    let (got_r2, got_d) = calculate_ld_metrics_dense(
        &p_const,
        0,
        0,
        &p2,
        g2.hets.cardinality(),
        g2.encoded_homs.cardinality(),
        n,
    );
    assert!(bits_eq(want_r2, got_r2));
    assert!(bits_eq(want_d, got_d));
    assert_eq!(got_r2, 0.0);
    assert_eq!(got_d, 0.0);
}

/// D' has-missing kernel corner cases vs the canonical croaring path:
/// self-pair with missing, and a tail-word case with missing on both
/// sides. `calculate_ld_metrics_dense_missing` otherwise has only the
/// randomized property test.
#[test]
fn ld_metrics_missing_self_pair_matches_oracle() {
    let n = 1024u32;
    let (h, a, m) = random_carriers_with_miss(n, 0.3, 0.05, 0.1, 0x33);
    let g = build_genotype_with_miss(&h, &a, &m);
    let p = pack(&g, n);
    let hc = g.hets.cardinality();
    let ac = g.encoded_homs.cardinality();
    let mc = g.missings.cardinality();
    let (want_r2, want_d) = calculate_ld_metrics(&g, &g, n);
    let (got_r2, got_d) = calculate_ld_metrics_dense_missing(&p, hc, ac, mc, &p, hc, ac, mc, n);
    assert!(bits_eq(want_r2, got_r2), "r² want={want_r2} got={got_r2}");
    assert!(bits_eq(want_d, got_d), "D' want={want_d} got={got_d}");
}

#[test]
fn ld_metrics_missing_tail_word_matches_oracle() {
    // N = 2049 straddles a 64-word boundary (tail word).
    let n = 2049u32;
    let (h1, a1, m1) = random_carriers_with_miss(n, 0.3, 0.05, 0.1, 0x44);
    let (h2, a2, m2) = random_carriers_with_miss(n, 0.3, 0.05, 0.1, 0x45);
    let g1 = build_genotype_with_miss(&h1, &a1, &m1);
    let g2 = build_genotype_with_miss(&h2, &a2, &m2);
    let p1 = pack(&g1, n);
    let p2 = pack(&g2, n);
    let (want_r2, want_d) = calculate_ld_metrics(&g1, &g2, n);
    let (got_r2, got_d) = calculate_ld_metrics_dense_missing(
        &p1,
        g1.hets.cardinality(),
        g1.encoded_homs.cardinality(),
        g1.missings.cardinality(),
        &p2,
        g2.hets.cardinality(),
        g2.encoded_homs.cardinality(),
        g2.missings.cardinality(),
        n,
    );
    assert!(bits_eq(want_r2, got_r2));
    assert!(bits_eq(want_d, got_d));
}

// ---------------- Property tests ----------------

/// 500 random seeds across a wider sample-size sweep. Bit-equal r².
#[test]
fn property_random_pairs_bit_identical_r2() {
    let mut rng = StdRng::seed_from_u64(0xCAFE);
    for _ in 0..500 {
        let n = rng.gen_range(64u32..8192);
        let hp = rng.gen_range(0.0..0.5);
        let ap_cap: f64 = (0.5_f64 - hp).max(1e-6);
        let ap = rng.gen_range(0.0..ap_cap);
        let (h1, a1) = random_carriers(n, hp, ap, rng.gen());
        let (h2, a2) = random_carriers(n, hp, ap, rng.gen());
        let g1 = build_genotype(&h1, &a1);
        let g2 = build_genotype(&h2, &a2);
        let p1 = pack(&g1, n);
        let p2 = pack(&g2, n);
        let h1c = g1.hets.cardinality();
        let a1c = g1.encoded_homs.cardinality();
        let h2c = g2.hets.cardinality();
        let a2c = g2.encoded_homs.cardinality();
        let want = calculate_r2_cached(&g1, h1c, a1c, 0, &g2, h2c, a2c, 0, n);
        let got = calculate_r2_dense(&p1, h1c, a1c, &p2, h2c, a2c, n);
        assert!(
            bits_eq(want, got),
            "random pair n={n} hp={hp:.3} ap={ap:.3}: want={want} got={got}"
        );
    }
}

#[test]
fn should_pack_threshold_behavior() {
    // Below threshold -> false; meeting threshold -> true.
    // With missings -> still packs (the hybrid kernel handles
    // missingness on the planes once they are built).
    assert!(!should_pack(DENSE_PACK_THRESHOLD - 1, 0, 0));
    assert!(should_pack(DENSE_PACK_THRESHOLD, 0, 0));
    assert!(should_pack(
        DENSE_PACK_THRESHOLD / 2,
        DENSE_PACK_THRESHOLD / 2,
        0
    ));
    // Has-missing dense variant: still eligible after Option-A
    // (hybrid path computes the missing terms on croaring).
    assert!(should_pack(DENSE_PACK_THRESHOLD, 0, 1));
    // Sparse + has-missing: still rejected (carrier count rules).
    assert!(!should_pack(DENSE_PACK_THRESHOLD - 1, 0, 1));
}

// ---------------- Hybrid (has-missing) bit-equality ----------------
//
// The hybrid kernel must produce the same r² and (r², D') as the
// canonical croaring slow path on every input combination involving
// missingness. Coverage spans:
//   - one-sided / both-sided / overlapping missing,
//   - dense carriers with sparse missing (the realistic case),
//   - dense carriers with dense missing (stress / regression net),
//   - tail-word boundaries with missings *in* the tail word,
//   - degenerate cases (fully missing, constant with missing,
//     self-pair with missing).
//
// All assertions are bit-identical (u64::to_bits == u64::to_bits).

/// Croaring oracle for the nine has-missing integer terms, mirroring
/// the has-missing branch of `calculate_r2_cached`.
fn croaring_counts9(a: &ETXRoaringGenotype, b: &ETXRoaringGenotype) -> Counts9 {
    Counts9 {
        hh: a.hets.and_cardinality(&b.hets),
        ha: a.hets.and_cardinality(&b.encoded_homs),
        ah: a.encoded_homs.and_cardinality(&b.hets),
        aa: a.encoded_homs.and_cardinality(&b.encoded_homs),
        m12: a.missings.and_cardinality(&b.missings),
        h1_m2: a.hets.and_cardinality(&b.missings),
        a1_m2: a.encoded_homs.and_cardinality(&b.missings),
        h2_m1: b.hets.and_cardinality(&a.missings),
        a2_m1: b.encoded_homs.and_cardinality(&a.missings),
    }
}

/// Helper: run the fused kernel(s) and assert (1) the fused 9-term
/// integer counts (scalar AND NEON/AVX2 backends) match the croaring
/// oracle, and (2) r² (cached) and (r², D') (full) are bit-identical
/// to the canonical croaring kernels for one (g1, g2, n) triple.
fn assert_hybrid_bits_identical(
    label: &str,
    g1: &ETXRoaringGenotype,
    g2: &ETXRoaringGenotype,
    n: u32,
) {
    let p1 = pack(g1, n);
    let p2 = pack(g2, n);
    let h1 = g1.hets.cardinality();
    let a1 = g1.encoded_homs.cardinality();
    let m1 = g1.missings.cardinality();
    let h2 = g2.hets.cardinality();
    let a2 = g2.encoded_homs.cardinality();
    let m2 = g2.missings.cardinality();

    // (1) Fused 9-term integer counts == croaring oracle, every backend.
    let want_counts = croaring_counts9(g1, g2);
    let scalar = dense_counts9_scalar(&p1, &p2);
    assert_eq!(
        want_counts, scalar,
        "{label}: scalar 9-term counts mismatch"
    );
    let dispatched = dense_counts9(&p1, &p2);
    assert_eq!(
        want_counts, dispatched,
        "{label}: dispatched 9-term counts mismatch"
    );
    #[cfg(target_arch = "aarch64")]
    {
        let neon = unsafe { dense_counts9_neon_impl(&p1, &p2) };
        assert_eq!(want_counts, neon, "{label}: NEON 9-term counts mismatch");
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let avx2 = unsafe { dense_counts9_avx2_impl(&p1, &p2) };
            assert_eq!(want_counts, avx2, "{label}: AVX2 9-term counts mismatch");
        }
    }

    // (2) r² and (r², D') bit-identical to the canonical kernels.
    let want_r2 = calculate_r2_cached(g1, h1, a1, m1, g2, h2, a2, m2, n);
    let got_r2 = calculate_r2_dense_missing(&p1, h1, a1, m1, &p2, h2, a2, m2, n);
    assert!(
        bits_eq(want_r2, got_r2),
        "{label}: r² mismatch want={want_r2} (bits={:#x}) got={got_r2} (bits={:#x})",
        want_r2.to_bits(),
        got_r2.to_bits(),
    );

    let (want_r2_full, want_d) = calculate_ld_metrics(g1, g2, n);
    let (got_r2_full, got_d) =
        calculate_ld_metrics_dense_missing(&p1, h1, a1, m1, &p2, h2, a2, m2, n);
    assert!(
        bits_eq(want_r2_full, got_r2_full),
        "{label}: r² (full) mismatch want={want_r2_full} got={got_r2_full}",
    );
    assert!(
        bits_eq(want_d, got_d),
        "{label}: D' mismatch want={want_d} got={got_d}",
    );
}

#[test]
fn hybrid_bit_identical_one_sided_missing() {
    let n = 256u32;
    let (h1, a1, _) = random_carriers_with_miss(n, 0.20, 0.05, 0.00, 0xAA);
    let (h2, a2, m2) = random_carriers_with_miss(n, 0.20, 0.05, 0.02, 0xBB);
    let g1 = build_genotype_with_miss(&h1, &a1, &[]);
    let g2 = build_genotype_with_miss(&h2, &a2, &m2);
    assert_hybrid_bits_identical("one_sided", &g1, &g2, n);
    // And with sides flipped, since h1_m2 / h2_m1 are asymmetric.
    assert_hybrid_bits_identical("one_sided_swap", &g2, &g1, n);
}

#[test]
fn hybrid_bit_identical_both_sided_missing() {
    let n = 1024u32;
    let (h1, a1, m1) = random_carriers_with_miss(n, 0.15, 0.04, 0.02, 0xCC);
    let (h2, a2, m2) = random_carriers_with_miss(n, 0.18, 0.03, 0.03, 0xDD);
    let g1 = build_genotype_with_miss(&h1, &a1, &m1);
    let g2 = build_genotype_with_miss(&h2, &a2, &m2);
    assert_hybrid_bits_identical("both_sided", &g1, &g2, n);
}

#[test]
fn hybrid_bit_identical_overlapping_missing() {
    // Explicitly overlap the missing ranges so `m12 > 0` and the
    // inclusion-exclusion contributes.
    let n = 512u32;
    let h1: Vec<u32> = (0..200).collect();
    let a1: Vec<u32> = (200..240).collect();
    let m1: Vec<u32> = (480..500).collect();
    let h2: Vec<u32> = (50..260).collect();
    let a2: Vec<u32> = (260..300).collect();
    let m2: Vec<u32> = (490..512).collect(); // overlaps m1 on [490, 500)
    let g1 = build_genotype_with_miss(&h1, &a1, &m1);
    let g2 = build_genotype_with_miss(&h2, &a2, &m2);
    assert_hybrid_bits_identical("overlapping_miss", &g1, &g2, n);
}

#[test]
fn hybrid_bit_identical_dense_with_sparse_missing() {
    // The realistic case: dense carrier sets comfortably above
    // the pack threshold, with low (~1 %) missingness on both sides.
    // Picks `n` so the expected `(het_p + alt_p) * n` substantially
    // exceeds `DENSE_PACK_THRESHOLD`, defeating sampling-noise
    // sensitivity at the threshold edge.
    let n = DENSE_PACK_THRESHOLD as u32 * 4;
    let (h1, a1, m1) = random_carriers_with_miss(n, 0.40, 0.10, 0.01, 0xE1);
    let (h2, a2, m2) = random_carriers_with_miss(n, 0.35, 0.12, 0.01, 0xE2);
    let g1 = build_genotype_with_miss(&h1, &a1, &m1);
    let g2 = build_genotype_with_miss(&h2, &a2, &m2);
    // Confirm we did stay above the dense threshold on both sides.
    assert!(should_pack(
        g1.hets.cardinality(),
        g1.encoded_homs.cardinality(),
        m1.len() as u64
    ));
    assert!(should_pack(
        g2.hets.cardinality(),
        g2.encoded_homs.cardinality(),
        m2.len() as u64
    ));
    assert_hybrid_bits_identical("dense_sparse_miss", &g1, &g2, n);
}

#[test]
fn hybrid_bit_identical_dense_with_dense_missing() {
    // Stress case: ~25 % missingness on both sides, still dense
    // carriers. The hybrid path is mathematically the same; this
    // test guards against any code path that would silently treat
    // m1/m2 as "small enough to ignore".
    let n = 4096u32;
    let (h1, a1, m1) = random_carriers_with_miss(n, 0.30, 0.10, 0.25, 0xF1);
    let (h2, a2, m2) = random_carriers_with_miss(n, 0.25, 0.10, 0.25, 0xF2);
    let g1 = build_genotype_with_miss(&h1, &a1, &m1);
    let g2 = build_genotype_with_miss(&h2, &a2, &m2);
    assert_hybrid_bits_identical("dense_dense_miss", &g1, &g2, n);
}

#[test]
fn hybrid_bit_identical_tail_word_with_missing() {
    // Sample counts that put the missing samples in the tail word
    // of the packed planes. Catches off-by-one in tail handling
    // (kernels K2/K3 special-case the last word).
    for &n in &[
        127u32, 128, 129, 255, 256, 257, 511, 512, 513, 1024, 1025, 2049, 4097,
    ] {
        // Inject missings near the upper end of the sample axis so
        // they hit (or straddle) the tail word.
        let mut h1 = Vec::new();
        let mut a1 = Vec::new();
        let mut h2 = Vec::new();
        let mut a2 = Vec::new();
        // Use random_carriers for the carrier bodies, then add a
        // handful of explicit tail-region missings.
        let (h1_body, a1_body) = random_carriers(n, 0.15, 0.05, 0xABCD ^ n as u64);
        let (h2_body, a2_body) = random_carriers(n, 0.18, 0.04, 0xDCBA ^ n as u64);
        // Reserve the last few samples (in the tail word) for missingness.
        let reserve_from = n.saturating_sub(5);
        for s in h1_body {
            if s < reserve_from {
                h1.push(s);
            }
        }
        for s in a1_body {
            if s < reserve_from {
                a1.push(s);
            }
        }
        for s in h2_body {
            if s < reserve_from {
                h2.push(s);
            }
        }
        for s in a2_body {
            if s < reserve_from {
                a2.push(s);
            }
        }
        let m1: Vec<u32> = (reserve_from..n).step_by(2).collect();
        let m2: Vec<u32> = (reserve_from..n).step_by(3).collect();
        let g1 = build_genotype_with_miss(&h1, &a1, &m1);
        let g2 = build_genotype_with_miss(&h2, &a2, &m2);
        assert_hybrid_bits_identical(&format!("tail_n={n}"), &g1, &g2, n);
    }
}

#[test]
fn hybrid_bit_identical_fully_missing_short_circuit() {
    // Every sample missing on one side -> n_valid < 2 -> both
    // kernels return 0.0 / (0.0, 0.0). Guards the early-return
    // path in `valid_marginals`.
    let n = 64u32;
    let g1 = build_genotype_with_miss(&[], &[], &(0..n).collect::<Vec<_>>());
    let (h2, a2) = random_carriers(n, 0.3, 0.1, 0x1234);
    let g2 = build_genotype_with_miss(&h2, &a2, &[]);
    assert_hybrid_bits_identical("fully_missing", &g1, &g2, n);
}

#[test]
fn hybrid_bit_identical_constant_with_missing() {
    // One side has no hets/alts (MAC=0) and some missing -> denom
    // collapses to 0.0 -> both kernels return 0.0.
    let n = 256u32;
    let g1 = build_genotype_with_miss(&[], &[], &[10, 11, 12]);
    let (h2, a2, m2) = random_carriers_with_miss(n, 0.20, 0.05, 0.02, 0x9999);
    let g2 = build_genotype_with_miss(&h2, &a2, &m2);
    assert_hybrid_bits_identical("constant_with_miss", &g1, &g2, n);
}

#[test]
fn hybrid_bit_identical_self_pair_with_missing() {
    // Self-pair when the variant has missings: r² should be 1.0
    // (perfect correlation on the non-missing samples) and both
    // kernels should agree.
    let n = 1024u32;
    let (h, a, m) = random_carriers_with_miss(n, 0.30, 0.05, 0.02, 0xBEEF);
    let g = build_genotype_with_miss(&h, &a, &m);
    assert_hybrid_bits_identical("self_pair_with_miss", &g, &g, n);
    // And the r² we got is essentially 1.0 (within float noise).
    let p = pack(&g, n);
    let h_c = g.hets.cardinality();
    let a_c = g.encoded_homs.cardinality();
    let m_c = g.missings.cardinality();
    let got = calculate_r2_dense_missing(&p, h_c, a_c, m_c, &p, h_c, a_c, m_c, n);
    assert!((got - 1.0).abs() < 1e-12, "self-pair r² = {got}");
}

/// Randomised property sweep across `(N, het_p, alt_p, miss_p)`.
/// Bit-identical r² AND D' on every instance.
#[test]
fn hybrid_property_random_pairs_bit_identical_r2_and_d() {
    let mut rng = StdRng::seed_from_u64(0xFEED_FACE);
    for _ in 0..400 {
        let n = rng.gen_range(64u32..8192);
        let mp = rng.gen_range(0.0..0.3);
        let hp = rng.gen_range(0.0..(0.5_f64 - mp).max(1e-6));
        let ap_cap: f64 = (1.0 - mp - hp).max(1e-6);
        let ap = rng.gen_range(0.0..ap_cap.min(0.3));
        let (h1, a1, m1) = random_carriers_with_miss(n, hp, ap, mp, rng.gen());
        let (h2, a2, m2) = random_carriers_with_miss(n, hp, ap, mp, rng.gen());
        let g1 = build_genotype_with_miss(&h1, &a1, &m1);
        let g2 = build_genotype_with_miss(&h2, &a2, &m2);
        assert_hybrid_bits_identical(
            &format!("rand n={n} hp={hp:.3} ap={ap:.3} mp={mp:.3}"),
            &g1,
            &g2,
            n,
        );
    }
}

// ---------------- Bitset-missing kernel bit-equality ----------------
//
// `calculate_r2_bitset_missing` must produce the same r² as the
// canonical croaring has-missing path on every input. The missings
// sets are converted to dense croaring `Bitset`s via `to_bitset()`,
// mirroring what the LD-prune source builds.

fn assert_bitset_missing_bits_identical(
    label: &str,
    g1: &ETXRoaringGenotype,
    g2: &ETXRoaringGenotype,
    n: u32,
) {
    let h1 = g1.hets.cardinality();
    let a1 = g1.encoded_homs.cardinality();
    let m1 = g1.missings.cardinality();
    let h2 = g2.hets.cardinality();
    let a2 = g2.encoded_homs.cardinality();
    let m2 = g2.missings.cardinality();

    // Dense bitset forms of the missings + carrier indices, as the
    // source would build for a sparse has-missing variant.
    let mb1 = g1.missings.to_bitset().expect("to_bitset miss1");
    let mb2 = g2.missings.to_bitset().expect("to_bitset miss2");
    let ci1 = CarrierIndices::from_genotype(g1);
    let ci2 = CarrierIndices::from_genotype(g2);

    let want = calculate_r2_cached(g1, h1, a1, m1, g2, h2, a2, m2, n);
    let got =
        calculate_r2_bitset_missing(g1, h1, a1, m1, &mb1, &ci1, g2, h2, a2, m2, &mb2, &ci2, n);
    assert!(
        bits_eq(want, got),
        "{label}: bitset-missing r² mismatch want={want} (bits={:#x}) got={got} (bits={:#x})",
        want.to_bits(),
        got.to_bits(),
    );
    assert_upper_bound_covers(label, g1, g2, n, want);
}

/// [`r2_upper_bound_bitset_missing`] is never below the exact r² when it
/// returns a bound, so a skip it decides cannot drop an edge.
fn assert_upper_bound_covers(
    label: &str,
    g1: &ETXRoaringGenotype,
    g2: &ETXRoaringGenotype,
    n: u32,
    exact: f64,
) -> Option<f64> {
    let (h1, a1, m1) = (
        g1.hets.cardinality(),
        g1.encoded_homs.cardinality(),
        g1.missings.cardinality(),
    );
    let (h2, a2, m2) = (
        g2.hets.cardinality(),
        g2.encoded_homs.cardinality(),
        g2.missings.cardinality(),
    );
    let mb1 = g1.missings.to_bitset().expect("to_bitset miss1");
    let mb2 = g2.missings.to_bitset().expect("to_bitset miss2");
    let ci1 = CarrierIndices::from_genotype(g1);
    let ci2 = CarrierIndices::from_genotype(g2);
    let ub =
        r2_upper_bound_bitset_missing(g1, h1, a1, m1, &mb1, &ci1, g2, h2, a2, m2, &mb2, &ci2, n);
    let croaring = r2_upper_bound_sparse_missing(g1, h1, a1, m1, g2, h2, a2, m2, n);
    assert_eq!(
        ub.map(f64::to_bits),
        croaring.map(f64::to_bits),
        "{label}: bitset and croaring carrier bounds differ",
    );
    if let Some(ub) = ub {
        assert!(
            ub >= exact * (1.0 - 1e-12),
            "{label}: upper bound {ub} below exact r² {exact}",
        );
    }
    ub
}

/// Missing calls placed on the other variant's carriers: the case a
/// per-variant count bound cannot rule out, and the one the carrier bound
/// must still cover exactly.
#[test]
fn bitset_missing_upper_bound_covers_structural_missingness() {
    let mut rng = StdRng::seed_from_u64(0x0b0d_5eed);
    let mut skippable = 0;
    for case in 0..400 {
        let n = rng.gen_range(256u32..6000);
        let carriers = rng.gen_range(2..(n / 8).max(3));
        let hidden = rng.gen_range(0..=carriers);
        let alt_every = rng.gen_range(2..12);
        // B carries 0..carriers; A carries the first `carriers - hidden` of
        // them plus a disjoint tail, and calls the hidden ones missing.
        let b_set: Vec<u32> = (0..carriers).collect();
        let (b_het, b_alt): (Vec<u32>, Vec<u32>) = b_set.iter().partition(|&&s| s % alt_every != 0);
        let shared = carriers - hidden;
        let tail = rng.gen_range(0..carriers.max(1));
        let a_set: Vec<u32> = (0..shared).chain(n - tail..n).collect();
        let (a_het, a_alt): (Vec<u32>, Vec<u32>) = a_set.iter().partition(|&&s| s % alt_every != 0);
        let extra = rng.gen_range(0..n / 4);
        let a_miss: Vec<u32> = (shared..carriers)
            .chain(carriers..(carriers + extra).min(n - tail))
            .collect();
        let b_miss: Vec<u32> = (n - tail..n).step_by(rng.gen_range(1..4)).collect();
        let ga = build_genotype_with_miss(&a_het, &a_alt, &a_miss);
        let gb = build_genotype_with_miss(&b_het, &b_alt, &b_miss);
        let exact = calculate_r2_cached(
            &ga,
            ga.hets.cardinality(),
            ga.encoded_homs.cardinality(),
            ga.missings.cardinality(),
            &gb,
            gb.hets.cardinality(),
            gb.encoded_homs.cardinality(),
            gb.missings.cardinality(),
            n,
        );
        for (label, g1, g2) in [("ab", &ga, &gb), ("ba", &gb, &ga)] {
            let ub = assert_upper_bound_covers(&format!("case {case} {label}"), g1, g2, n, exact);
            if ub.is_some_and(|ub| ub < 0.5) {
                skippable += 1;
            }
        }
    }
    assert!(skippable > 0, "the bound never fell below 0.5");
}

/// Rare variants with no shared carriers and modest missingness: the bound
/// sits far below any useful threshold.
#[test]
fn bitset_missing_upper_bound_is_tight_for_disjoint_rare_variants() {
    let n = 50_000u32;
    let ga = build_genotype_with_miss(&[1, 2, 3], &[], &(1_000..2_000).collect::<Vec<_>>());
    let gb = build_genotype_with_miss(&[10, 11], &[12], &(1_500..2_600).collect::<Vec<_>>());
    let ub = assert_upper_bound_covers("disjoint", &ga, &gb, n, 0.0).expect("bounded");
    assert!(ub < 1e-6, "ub={ub}");
}

#[test]
fn bitset_missing_bit_identical_sparse_and_dense() {
    let n = 4096u32;
    // sparse carriers, both sides missing
    let (h1, a1, m1) = random_carriers_with_miss(n, 0.01, 0.002, 0.02, 0x71);
    let (h2, a2, m2) = random_carriers_with_miss(n, 0.01, 0.002, 0.02, 0x72);
    let g1 = build_genotype_with_miss(&h1, &a1, &m1);
    let g2 = build_genotype_with_miss(&h2, &a2, &m2);
    assert_bitset_missing_bits_identical("sparse_both_miss", &g1, &g2, n);

    // dense × sparse, both missing (the mixed routing class)
    let (h3, a3, m3) = random_carriers_with_miss(n, 0.40, 0.10, 0.02, 0x73);
    let g3 = build_genotype_with_miss(&h3, &a3, &m3);
    assert_bitset_missing_bits_identical("dense_x_sparse_miss", &g3, &g1, n);
    assert_bitset_missing_bits_identical("sparse_x_dense_miss", &g1, &g3, n);
}

#[test]
fn bitset_missing_bit_identical_overlapping_and_one_sided() {
    let n = 512u32;
    // overlapping missing ranges so m12 > 0
    let h1: Vec<u32> = (0..40).collect();
    let a1: Vec<u32> = (40..50).collect();
    let m1: Vec<u32> = (480..500).collect();
    let h2: Vec<u32> = (5..60).collect();
    let a2: Vec<u32> = (60..70).collect();
    let m2: Vec<u32> = (490..512).collect(); // overlaps m1 on [490, 500)
    let g1 = build_genotype_with_miss(&h1, &a1, &m1);
    let g2 = build_genotype_with_miss(&h2, &a2, &m2);
    assert_bitset_missing_bits_identical("overlapping", &g1, &g2, n);
    assert_bitset_missing_bits_identical("overlapping_swap", &g2, &g1, n);
}

#[test]
fn bitset_missing_bit_identical_tail_word() {
    // Missings straddling the tail word of the sample axis.
    for &n in &[
        127u32, 128, 129, 255, 256, 257, 511, 512, 513, 1024, 1025, 2049, 4097,
    ] {
        let reserve_from = n.saturating_sub(5);
        let (h1b, a1b) = random_carriers(n, 0.05, 0.01, 0x1357 ^ n as u64);
        let (h2b, a2b) = random_carriers(n, 0.06, 0.01, 0x2468 ^ n as u64);
        let h1: Vec<u32> = h1b.into_iter().filter(|&s| s < reserve_from).collect();
        let a1: Vec<u32> = a1b.into_iter().filter(|&s| s < reserve_from).collect();
        let h2: Vec<u32> = h2b.into_iter().filter(|&s| s < reserve_from).collect();
        let a2: Vec<u32> = a2b.into_iter().filter(|&s| s < reserve_from).collect();
        let m1: Vec<u32> = (reserve_from..n).step_by(2).collect();
        let m2: Vec<u32> = (reserve_from..n).step_by(3).collect();
        let g1 = build_genotype_with_miss(&h1, &a1, &m1);
        let g2 = build_genotype_with_miss(&h2, &a2, &m2);
        assert_bitset_missing_bits_identical(&format!("tail_n={n}"), &g1, &g2, n);
    }
}

#[test]
fn bitset_missing_property_random_pairs_bit_identical() {
    let mut rng = StdRng::seed_from_u64(0x5175_7479);
    for _ in 0..300 {
        let n = rng.gen_range(64u32..8192);
        let mp = rng.gen_range(0.0..0.3);
        let hp = rng.gen_range(0.0..(0.5_f64 - mp).max(1e-6));
        let ap_cap: f64 = (1.0 - mp - hp).max(1e-6);
        let ap = rng.gen_range(0.0..ap_cap.min(0.3));
        let (h1, a1, m1) = random_carriers_with_miss(n, hp, ap, mp, rng.gen());
        let (h2, a2, m2) = random_carriers_with_miss(n, hp, ap, mp, rng.gen());
        let g1 = build_genotype_with_miss(&h1, &a1, &m1);
        let g2 = build_genotype_with_miss(&h2, &a2, &m2);
        assert_bitset_missing_bits_identical(
            &format!("rand n={n} hp={hp:.3} ap={ap:.3} mp={mp:.3}"),
            &g1,
            &g2,
            n,
        );
    }
}

// ---------------- Routing predicates & accessors ----------------

#[test]
fn use_fused_missing_at_threshold_boundary() {
    // `m1 + m2 >= MISS_FUSED_THRESHOLD`.
    assert!(!use_fused_missing(MISS_FUSED_THRESHOLD - 1, 0));
    assert!(use_fused_missing(MISS_FUSED_THRESHOLD, 0));
    // Split across both sides at exactly the threshold.
    assert!(use_fused_missing(
        MISS_FUSED_THRESHOLD / 2,
        MISS_FUSED_THRESHOLD - MISS_FUSED_THRESHOLD / 2
    ));
}

#[test]
fn should_build_miss_bitset_at_threshold_boundary() {
    assert!(!should_build_miss_bitset(MISS_BITSET_THRESHOLD - 1));
    assert!(should_build_miss_bitset(MISS_BITSET_THRESHOLD));
}

#[test]
fn packed_planes_accessors_expose_layout_and_planes() {
    // N=130 -> ceil(130/64) = 3 words. Carriers land in the expected words.
    let n = 130u32;
    let g = build_genotype_with_miss(&[0, 65], &[1], &[129]);
    let p = pack(&g, n);
    assert_eq!(p.words(), 3);
    assert_eq!(p.het().len(), 3);
    assert_eq!(p.alt().len(), 3);
    assert_eq!(p.miss().len(), 3);
    // het sample 0 -> word 0 bit 0; het sample 65 -> word 1 bit 1.
    assert_eq!(p.het()[0] & 1, 1);
    assert_eq!((p.het()[1] >> 1) & 1, 1);
    // alt sample 1 -> word 0 bit 1.
    assert_eq!((p.alt()[0] >> 1) & 1, 1);
    // missing sample 129 -> word 2 bit 1.
    assert_eq!((p.miss()[2] >> 1) & 1, 1);
}

/// Apply a fixed permutation to sample indices, remapping both variants
/// consistently. Carriers keep their pairwise relationships, so r² and D'
/// must be invariant.
fn permute(g: &ETXRoaringGenotype, perm: &[u32]) -> ETXRoaringGenotype {
    let map = |bm: &Bitmap| -> Vec<u32> { bm.iter().map(|s| perm[s as usize]).collect() };
    build_genotype_with_miss(&map(&g.hets), &map(&g.encoded_homs), &map(&g.missings))
}

proptest::proptest! {
    /// Permutation invariance: consistently relabelling samples across a
    /// variant pair preserves r² (and D'). No other test covers this for any
    /// kernel. Uses the missing-free dense kernel.
    #[test]
    fn r2_permutation_invariant(seed in proptest::prelude::any::<u64>()) {
        let n = 512u32;
        let mut rng = StdRng::seed_from_u64(seed);
        let (h1, a1) = random_carriers(n, 0.3, 0.05, rng.gen());
        let (h2, a2) = random_carriers(n, 0.3, 0.05, rng.gen());
        let g1 = build_genotype(&h1, &a1);
        let g2 = build_genotype(&h2, &a2);

        // Fisher-Yates permutation of 0..n.
        let mut perm: Vec<u32> = (0..n).collect();
        for i in (1..n as usize).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        let g1p = permute(&g1, &perm);
        let g2p = permute(&g2, &perm);

        let base = calculate_r2_dense(
            &pack(&g1, n), g1.hets.cardinality(), g1.encoded_homs.cardinality(),
            &pack(&g2, n), g2.hets.cardinality(), g2.encoded_homs.cardinality(), n,
        );
        let permd = calculate_r2_dense(
            &pack(&g1p, n), g1p.hets.cardinality(), g1p.encoded_homs.cardinality(),
            &pack(&g2p, n), g2p.hets.cardinality(), g2p.encoded_homs.cardinality(), n,
        );
        proptest::prop_assert!(bits_eq(base, permd), "r² changed under permutation: {base} vs {permd}");
    }

    /// Cross-kernel numeric equality for sparse has-missing pairs: the
    /// dense-missing and bitset-missing kernels are invoked directly (not
    /// through production routing, which would pick only the bitset path at
    /// these carrier rates) and must produce identical r². This guards that
    /// the two implementations agree wherever `pair_r2_with_planes` could
    /// route to either.
    #[test]
    fn bitset_missing_equals_dense_missing_kernel(seed in proptest::prelude::any::<u64>()) {
        let n = 1024u32;
        let mut rng = StdRng::seed_from_u64(seed);
        // Sparse carriers, substantial missing on both sides.
        let (h1, a1, m1) = random_carriers_with_miss(n, 0.02, 0.005, 0.15, rng.gen());
        let (h2, a2, m2) = random_carriers_with_miss(n, 0.02, 0.005, 0.15, rng.gen());
        let g1 = build_genotype_with_miss(&h1, &a1, &m1);
        let g2 = build_genotype_with_miss(&h2, &a2, &m2);
        let (h1c, a1c, m1c) = (g1.hets.cardinality(), g1.encoded_homs.cardinality(), g1.missings.cardinality());
        let (h2c, a2c, m2c) = (g2.hets.cardinality(), g2.encoded_homs.cardinality(), g2.missings.cardinality());

        let dense = calculate_r2_dense_missing(
            &pack(&g1, n), h1c, a1c, m1c,
            &pack(&g2, n), h2c, a2c, m2c, n,
        );
        let bitset = calculate_r2_bitset_missing(
            &g1, h1c, a1c, m1c,
            &g1.missings.to_bitset().unwrap(), &CarrierIndices::from_genotype(&g1),
            &g2, h2c, a2c, m2c,
            &g2.missings.to_bitset().unwrap(), &CarrierIndices::from_genotype(&g2),
            n,
        );
        proptest::prop_assert!(bits_eq(dense, bitset), "kernel mismatch: dense={dense} bitset={bitset}");
    }
}
