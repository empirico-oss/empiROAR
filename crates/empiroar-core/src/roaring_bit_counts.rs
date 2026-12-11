use crate::genetic_utils::ETXRoaringGenotype;

//LD functions

// =====================================================================
// Shared LD arithmetic
//
// Every LD kernel in this crate — the canonical croaring path, the
// cached fast/slow paths, and the packed-plane dense kernels in
// [`crate::packed_dense`] — ends with the *same* sequence of f64 ops
// against the *same* integer inputs: per-side valid het/alt counts
// `(h_v, a_v)`, the four cross-counts `(hh, ha, ah, aa)`, and a
// jointly-valid sample count `n_valid`. Centralising that arithmetic
// here (rather than copy-pasting it across four kernels and asserting
// bit-equality test by test) makes bit-equality *structural*: every
// caller computes the same expression because there is only one
// expression, full stop.
//
// The helpers are public so [`empiroar::packed_dense`] can reuse them.

/// Pre-computed integer counts for the LD r²/D' formulas.
///
/// `n_valid` is the number of samples non-missing in BOTH variants
/// (i.e. `total_samples - |miss1 ∪ miss2|`). `h_v` / `a_v` are the
/// per-variant het / alt-hom counts AFTER subtracting carriers that
/// are missing on the opposite side; the missing-free fast paths just
/// pass the raw `h_i` / `a_i` because nothing needs to be subtracted.
/// `hh/ha/ah/aa` are the four genotype cross-counts.
#[derive(Debug, Clone, Copy)]
pub struct LdCounts {
    pub n_valid: u64,
    pub h1_v: u64,
    pub a1_v: u64,
    pub h2_v: u64,
    pub a2_v: u64,
    pub hh: u64,
    pub ha: u64,
    pub ah: u64,
    pub aa: u64,
}

/// Compute r² from the integer counts in [`LdCounts`].
///
/// Returns `0.0` when fewer than two samples are jointly non-missing
/// or when either variant has zero variance (the denominator collapses
/// to zero), exactly matching the historical behaviour of the
/// canonical kernel.
#[inline]
#[allow(non_snake_case)]
pub fn r2_from_counts(c: LdCounts) -> f64 {
    if c.n_valid < 2 {
        return 0.0;
    }
    let n = c.n_valid as f64;
    let h1_v = c.h1_v as f64;
    let a1_v = c.a1_v as f64;
    let h2_v = c.h2_v as f64;
    let a2_v = c.a2_v as f64;

    let sx = h1_v + 2.0 * a1_v;
    let sxx = h1_v + 4.0 * a1_v;
    let sy = h2_v + 2.0 * a2_v;
    let syy = h2_v + 4.0 * a2_v;
    let sxy = (c.hh as f64) + 2.0 * (c.ha as f64) + 2.0 * (c.ah as f64) + 4.0 * (c.aa as f64);

    let cov_n = n * sxy - sx * sy;
    let var_x_n = n * sxx - sx * sx;
    let var_y_n = n * syy - sy * sy;
    let denom = var_x_n * var_y_n;

    if denom > 0.0 {
        ((cov_n * cov_n) / denom).min(1.0)
    } else {
        0.0
    }
}

/// Compute `(r², D')` from the integer counts in [`LdCounts`].
///
/// D' uses the standard sign-dependent `D_max` bound; both metrics are
/// clamped to `[0.0, 1.0]`. Returns `(0.0, 0.0)` when r² would return
/// `0.0` for the degenerate cases described in [`r2_from_counts`].
///
/// This delegates to [`ld_metrics_signed_from_counts`] and drops the sign, so
/// the two functions are guaranteed to agree bit-for-bit on `(r², D')`.
#[inline]
#[allow(non_snake_case)]
pub fn ld_metrics_from_counts(c: LdCounts) -> (f64, f64) {
    let (r2, d_prime, _sign) = ld_metrics_signed_from_counts(c);
    (r2, d_prime)
}

/// Sign of the composite linkage disequilibrium for a pair.
///
/// The sign of the genotype covariance `cov(X, Y)` (equivalently of the
/// composite `D`), where `X`/`Y` are ALT-dosage columns. Because ALT is
/// counted at both loci, [`LdSign::Positive`] means the two ALT alleles are
/// positively associated (ALT–ALT and REF–REF are the coupled allele pairs),
/// and [`LdSign::Negative`] means ALT at one locus tracks REF at the other
/// (ALT–REF / REF–ALT). [`LdSign::Zero`] is the degenerate / no-covariance
/// case (also used when a variant is constant or `n_valid < 2`).
///
/// This is *composite* (genotype-covariance) LD direction — not an
/// EM-inferred haplotype phase. It is symmetric in the two variants, so it is
/// well-defined regardless of which endpoint is treated as the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LdSign {
    Positive,
    Negative,
    Zero,
}

impl LdSign {
    /// Multiplier to apply to an unsigned magnitude (`+1.0`, `-1.0`, `0.0`).
    #[inline]
    pub fn multiplier(self) -> f64 {
        match self {
            LdSign::Positive => 1.0,
            LdSign::Negative => -1.0,
            LdSign::Zero => 0.0,
        }
    }

    /// Re-reference this ALT-referenced sign to the *minor* allele at each
    /// locus.
    ///
    /// The composite [`LdSign`] is defined relative to ALT dosage at both
    /// loci, so its meaning depends on whichever way the reference assigned
    /// REF/ALT. Re-referencing to the minor allele makes the direction
    /// biologically stable: [`LdSign::Positive`] then means the two *minor*
    /// alleles are coupled (co-occur on the same haplotype background), which
    /// is invariant to a REF/ALT flip at either locus (except when a flip
    /// moves an allele frequency across `0.5`).
    ///
    /// `alt_af_a` / `alt_af_b` are the raw ALT allele frequencies at each
    /// locus. ALT is treated as the minor allele iff its frequency is
    /// `<= 0.5`, so the `0.5` tie deterministically keeps ALT as minor. The
    /// sign flips once per locus whose ALT is the *major* allele. [`LdSign::Zero`]
    /// is returned unchanged (degenerate / no-covariance pairs have no
    /// direction to re-reference).
    #[inline]
    pub fn minor_referenced(self, alt_af_a: f64, alt_af_b: f64) -> LdSign {
        // ALT is the minor allele iff its frequency is `<= 0.5`; a locus whose
        // ALT is the *major* allele contributes a flip.
        self.flipped_by(alt_af_a > 0.5, alt_af_b > 0.5)
    }

    /// Re-reference this *stored-slot* sign to the original ALT allele at each
    /// locus.
    ///
    /// The composite [`LdSign`] returned by the kernels is relative to the
    /// dosage stored in each variant's ALT slot. When a dataset is
    /// minor-allele-encoded (or reference-aligned), that stored slot may be the
    /// complement of the original ALT allele. Complementing one locus's dosage
    /// (`x -> 2 - x`) negates the covariance, so the sign flips once per locus
    /// whose stored slot differs from the original ALT. `flip_a` / `flip_b` are
    /// those per-locus predicates (typically
    /// `DatasetGenotypeCoding::requires_alt_complement`). [`LdSign::Zero`] is
    /// returned unchanged. This makes `r_signed` / `dprime_signed` /
    /// `phase_allele*` and the `window_dprime_signed` gate original-ALT-centric
    /// regardless of storage encoding.
    #[inline]
    pub fn alt_referenced(self, flip_a: bool, flip_b: bool) -> LdSign {
        self.flipped_by(flip_a, flip_b)
    }

    /// Invert the sign iff exactly one of the two per-locus flips is set (XOR):
    /// an even number of flips preserves the sign, an odd number inverts it.
    /// [`LdSign::Zero`] is a no-op (no direction to re-reference).
    #[inline]
    fn flipped_by(self, flip_a: bool, flip_b: bool) -> LdSign {
        if flip_a ^ flip_b {
            match self {
                LdSign::Positive => LdSign::Negative,
                LdSign::Negative => LdSign::Positive,
                LdSign::Zero => LdSign::Zero,
            }
        } else {
            self
        }
    }
}

/// Compute `(r², D', sign)` from the integer counts in [`LdCounts`].
///
/// The `(r², D')` pair is bit-for-bit identical to [`ld_metrics_from_counts`]
/// (that function is defined in terms of this one). `sign` is the direction of
/// the composite disequilibrium `D` (see [`LdSign`]); callers that want signed
/// metrics use `sign.multiplier() * r2.sqrt()` and `sign.multiplier() * d_prime`.
#[inline]
#[allow(non_snake_case)]
pub fn ld_metrics_signed_from_counts(c: LdCounts) -> (f64, f64, LdSign) {
    if c.n_valid < 2 {
        return (0.0, 0.0, LdSign::Zero);
    }
    let n = c.n_valid as f64;
    let h1_v = c.h1_v as f64;
    let a1_v = c.a1_v as f64;
    let h2_v = c.h2_v as f64;
    let a2_v = c.a2_v as f64;

    let sx = h1_v + 2.0 * a1_v;
    let sxx = h1_v + 4.0 * a1_v;
    let sy = h2_v + 2.0 * a2_v;
    let syy = h2_v + 4.0 * a2_v;
    let sxy = (c.hh as f64) + 2.0 * (c.ha as f64) + 2.0 * (c.ah as f64) + 4.0 * (c.aa as f64);

    let cov_n = n * sxy - sx * sy;
    let var_x_n = n * sxx - sx * sx;
    let var_y_n = n * syy - sy * sy;
    let denom = var_x_n * var_y_n;

    let r2 = if denom > 0.0 {
        ((cov_n * cov_n) / denom).min(1.0)
    } else {
        0.0
    };

    // Haplotype-level disequilibrium estimated from genotype dosages:
    //   D = cov(X, Y) / 2 = (n·sxy - sx·sy) / (2 n²).
    let p_a = sx / (2.0 * n);
    let p_b = sy / (2.0 * n);
    let p_a_comp = 1.0 - p_a;
    let p_b_comp = 1.0 - p_b;
    let d = cov_n / (2.0 * n * n);
    let d_max = if d < 0.0 {
        f64::min(p_a * p_b, p_a_comp * p_b_comp)
    } else {
        f64::min(p_a * p_b_comp, p_a_comp * p_b)
    };
    let d_prime = if d_max > 1e-32 {
        (d.abs() / d_max).min(1.0)
    } else {
        0.0
    };

    // Sign of the composite D (== sign of cov_n). Only meaningful when both
    // metrics are non-degenerate; a zero/degenerate covariance is `Zero`.
    let sign = if denom <= 0.0 || cov_n == 0.0 {
        LdSign::Zero
    } else if cov_n > 0.0 {
        LdSign::Positive
    } else {
        LdSign::Negative
    };

    (r2, d_prime, sign)
}

/// LD metrics from genotype dosages (no haplotype EM, no `ref_hom` intersections).
///
/// Returns `(r2, d_prime)` where `r2` is the **composite genotypic r²** — the squared
/// Pearson correlation of `{0, 1, 2}` dosages over samples non-missing in both
/// variants — and `d_prime` is the composite-disequilibrium D' using the standard
/// D_max bound. The kernel uses only the per-variant `hets`, `encoded_homs`, and
/// `missings` Roaring bitmaps; it never materializes the reference-homozygote
/// complement, since that is the densest container and dominates per-pair cost. All
/// counts are derived from nine sparse-vs-medium AND-cardinality calls plus
/// per-variant cardinalities.
///
/// Guarantees:
/// - `r2 ∈ [0.0, 1.0]` (clamped via `.min(1.0)` against floating-point overshoot).
/// - `d_prime ∈ [0.0, 1.0]` (returns `|D| / D_max`, never the signed value).
/// - Returns `(0.0, 0.0)` when fewer than two samples are jointly non-missing,
///   when one variant is constant (zero variance), or when `D_max` is degenerate.
#[allow(non_snake_case)]
pub fn calculate_ld_metrics(
    genotype1: &ETXRoaringGenotype,
    genotype2: &ETXRoaringGenotype,
    total_samples: u32,
) -> (f64, f64) {
    match ld_counts_for_pair(genotype1, genotype2, total_samples) {
        Some(counts) => ld_metrics_from_counts(counts),
        None => (0.0, 0.0),
    }
}

/// Signed variant of [`calculate_ld_metrics`]: also returns the composite-LD
/// direction ([`LdSign`]). The `(r², D')` pair is bit-identical to the
/// unsigned function on the same inputs.
#[allow(non_snake_case)]
pub fn calculate_ld_metrics_signed(
    genotype1: &ETXRoaringGenotype,
    genotype2: &ETXRoaringGenotype,
    total_samples: u32,
) -> (f64, f64, LdSign) {
    match ld_counts_for_pair(genotype1, genotype2, total_samples) {
        Some(counts) => ld_metrics_signed_from_counts(counts),
        None => (0.0, 0.0, LdSign::Zero),
    }
}

/// Build the [`LdCounts`] for a genotype pair via the canonical croaring
/// intersections. Returns `None` when fewer than two samples are jointly
/// non-missing (the degenerate case shared by both metric functions).
#[allow(non_snake_case)]
fn ld_counts_for_pair(
    genotype1: &ETXRoaringGenotype,
    genotype2: &ETXRoaringGenotype,
    total_samples: u32,
) -> Option<LdCounts> {
    let m1 = genotype1.missings.cardinality();
    let m2 = genotype2.missings.cardinality();
    let m12 = genotype1.missings.and_cardinality(&genotype2.missings);

    // Inclusion-exclusion: |missings1 ∪ missings2| = m1 + m2 - m12, bounded above
    // by total_samples. We collapse the union before subtracting so the unsigned
    // arithmetic cannot underflow when both variants are mostly-missing
    // (m1 + m2 > total_samples while m1 + m2 - m12 ≤ total_samples).
    let union_missing = m1 + m2 - m12;
    let n_valid = total_samples as u64 - union_missing;
    if n_valid < 2 {
        return None;
    }

    let h1 = genotype1.hets.cardinality();
    let a1 = genotype1.encoded_homs.cardinality();
    let h2 = genotype2.hets.cardinality();
    let a2 = genotype2.encoded_homs.cardinality();

    let h1_m2 = genotype1.hets.and_cardinality(&genotype2.missings);
    let a1_m2 = genotype1.encoded_homs.and_cardinality(&genotype2.missings);
    let h2_m1 = genotype2.hets.and_cardinality(&genotype1.missings);
    let a2_m1 = genotype2.encoded_homs.and_cardinality(&genotype1.missings);

    let hh = genotype1.hets.and_cardinality(&genotype2.hets);
    let ha = genotype1.hets.and_cardinality(&genotype2.encoded_homs);
    let ah = genotype1.encoded_homs.and_cardinality(&genotype2.hets);
    let aa = genotype1
        .encoded_homs
        .and_cardinality(&genotype2.encoded_homs);

    Some(LdCounts {
        n_valid,
        h1_v: h1 - h1_m2,
        a1_v: a1 - a1_m2,
        h2_v: h2 - h2_m1,
        a2_v: a2 - a2_m1,
        hh,
        ha,
        ah,
        aa,
    })
}

/// Composite genotypic r² using pre-computed per-variant cardinalities.
///
/// Companion to [`calculate_ld_metrics`] for the LD-prune scan, which calls
/// this routine once per windowed pair. Bit-identical to
/// `calculate_ld_metrics(...).0` for the same inputs:
///
/// - The cached `h_i, a_i, m_i` are exactly the integers `calculate_ld_metrics`
///   would compute from the bitmaps (`hets.cardinality()` etc.), so the
///   `(h_i - h_i_m_j) as f64` and subsequent arithmetic sequence is unchanged.
/// - When `m1 == 0 && m2 == 0` we take a fast path that skips `m12`,
///   `h1_m2`, `a1_m2`, `h2_m1`, `a2_m1` — each of which is provably zero
///   (an `and_cardinality` against an empty `missings` bitmap is exactly 0),
///   so the f64 values being summed/subtracted are the same and the result
///   is bit-identical to the slow path.
///
/// Per-pair op count drops from `6 cardinality() + 9 and_cardinality()` in
/// `calculate_ld_metrics` to:
///
/// - `0 + 4` ops in the missing-free fast path (`hh, ha, ah, aa` only); or
/// - `0 + 9` ops in the has-missing branch (cardinalities cached, all 9
///   bitmap intersections still required).
///
/// D' is intentionally not returned — the prune scan does not consume it,
/// and dropping it removes the `sqrt`/`p_a`/`p_b`/`d_max` work from every
/// pair. For the LD-pairs reporting runner, keep using
/// [`calculate_ld_metrics`] which returns both metrics.
///
/// Missing-free pairs skip the four het/alt × missing intersections,
/// which are identically zero when both missings bitmaps are empty.
#[allow(non_snake_case)]
#[allow(clippy::too_many_arguments)]
pub fn calculate_r2_cached(
    genotype1: &ETXRoaringGenotype,
    h1: u64,
    a1: u64,
    m1: u64,
    genotype2: &ETXRoaringGenotype,
    h2: u64,
    a2: u64,
    m2: u64,
    total_samples: u32,
) -> f64 {
    // Missing-free fast path: skips m12 and the four h/a × missing
    // intersections — each of which would be zero on these inputs anyway.
    if m1 == 0 && m2 == 0 {
        let n_valid = total_samples as u64;
        if n_valid < 2 {
            return 0.0;
        }

        let hh = genotype1.hets.and_cardinality(&genotype2.hets);
        let ha = genotype1.hets.and_cardinality(&genotype2.encoded_homs);
        let ah = genotype1.encoded_homs.and_cardinality(&genotype2.hets);
        let aa = genotype1
            .encoded_homs
            .and_cardinality(&genotype2.encoded_homs);

        return r2_from_counts(LdCounts {
            n_valid,
            h1_v: h1,
            a1_v: a1,
            h2_v: h2,
            a2_v: a2,
            hh,
            ha,
            ah,
            aa,
        });
    }

    // Has-missing branch: identical arithmetic to calculate_ld_metrics, just
    // with cached h_i / a_i / m_i (same integers) instead of fresh
    // cardinality() calls.
    let m12 = genotype1.missings.and_cardinality(&genotype2.missings);

    let union_missing = m1 + m2 - m12;
    let n_valid = total_samples as u64 - union_missing;
    if n_valid < 2 {
        return 0.0;
    }

    let h1_m2 = genotype1.hets.and_cardinality(&genotype2.missings);
    let a1_m2 = genotype1.encoded_homs.and_cardinality(&genotype2.missings);
    let h2_m1 = genotype2.hets.and_cardinality(&genotype1.missings);
    let a2_m1 = genotype2.encoded_homs.and_cardinality(&genotype1.missings);

    let hh = genotype1.hets.and_cardinality(&genotype2.hets);
    let ha = genotype1.hets.and_cardinality(&genotype2.encoded_homs);
    let ah = genotype1.encoded_homs.and_cardinality(&genotype2.hets);
    let aa = genotype1
        .encoded_homs
        .and_cardinality(&genotype2.encoded_homs);

    r2_from_counts(LdCounts {
        n_valid,
        h1_v: h1 - h1_m2,
        a1_v: a1 - a1_m2,
        h2_v: h2 - h2_m1,
        a2_v: a2 - a2_m1,
        hh,
        ha,
        ah,
        aa,
    })
}

#[cfg(test)]
mod cached_kernel_tests {
    //! Bit-equality guard between [`calculate_r2_cached`] and the canonical
    //! [`calculate_ld_metrics`] r² output. The fast path skips terms that are
    //! provably zero on missing-free inputs, and the slow path uses cached
    //! cardinalities (same integers); both must agree to the last bit so the
    //! [`super::ETXRoaringGenotype`]-driven `ConflictEdge.r2` written by the
    //! prune scan is identical to what `calculate_ld_metrics` would produce.
    //!
    //! Coverage spans: missing-free (fast path), one-sided missing, both-sided
    //! missing, fully-missing degenerate cases, MAC=0 / constant variants,
    //! and dense (bitset-container, > 4 K elements) variants so we exercise
    //! both roaring container kinds.
    use super::*;
    use croaring::Bitmap;
    use std::collections::BTreeSet;
    use std::collections::HashSet;
    use std::hash::Hasher;

    fn bitmap_from(samples: &[u32]) -> Bitmap {
        let mut b = Bitmap::new();
        for &s in samples {
            b.add(s);
        }
        b
    }

    fn variant(id: &str, hets: &[u32], alt: &[u32], miss: &[u32]) -> ETXRoaringGenotype {
        // The three categories must be disjoint for a well-formed genotype;
        // assert so tests catch authoring mistakes early.
        let hets_set: HashSet<u32> = hets.iter().copied().collect();
        let alt_set: HashSet<u32> = alt.iter().copied().collect();
        let miss_set: HashSet<u32> = miss.iter().copied().collect();
        assert!(hets_set.is_disjoint(&alt_set));
        assert!(hets_set.is_disjoint(&miss_set));
        assert!(alt_set.is_disjoint(&miss_set));
        let mut g = ETXRoaringGenotype::new(id.to_string());
        g.hets = bitmap_from(hets);
        g.encoded_homs = bitmap_from(alt);
        g.missings = bitmap_from(miss);
        g
    }

    fn aggregates(g: &ETXRoaringGenotype) -> (u64, u64, u64) {
        (
            g.hets.cardinality(),
            g.encoded_homs.cardinality(),
            g.missings.cardinality(),
        )
    }

    fn bits_eq(a: f64, b: f64) -> bool {
        // Bit-identical comparison via the canonical raw u64 form. We don't
        // tolerate any ULP drift here — the cached kernel must reproduce
        // calculate_ld_metrics exactly.
        a.to_bits() == b.to_bits()
    }

    fn assert_bit_identical(
        label: &str,
        g1: &ETXRoaringGenotype,
        g2: &ETXRoaringGenotype,
        total: u32,
    ) {
        let (h1, a1, m1) = aggregates(g1);
        let (h2, a2, m2) = aggregates(g2);
        let (expected_r2, _dprime) = calculate_ld_metrics(g1, g2, total);
        let actual_r2 = calculate_r2_cached(g1, h1, a1, m1, g2, h2, a2, m2, total);
        assert!(
            bits_eq(expected_r2, actual_r2),
            "{label}: expected r2={expected_r2:?} (bits={:#x}), got {actual_r2:?} (bits={:#x})",
            expected_r2.to_bits(),
            actual_r2.to_bits(),
        );
    }

    // Simple xorshift-style PRNG so tests are deterministic and don't pull
    // in `rand`.
    struct LcgRng(u64);
    impl LcgRng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_add(0x9E3779B97F4A7C15))
        }
        fn next(&mut self) -> u64 {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            h.write_u64(self.0);
            self.0 = h.finish();
            self.0
        }
    }

    fn random_partition(
        seed: u64,
        total_samples: u32,
        het_frac: f64,
        alt_frac: f64,
        miss_frac: f64,
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        // Pick disjoint subsets by drawing a random class per sample.
        let mut rng = LcgRng::new(seed);
        let mut hets: Vec<u32> = Vec::new();
        let mut alts: Vec<u32> = Vec::new();
        let mut miss: Vec<u32> = Vec::new();
        let mut classes: BTreeSet<u32> = BTreeSet::new();
        let cum_h = het_frac;
        let cum_a = het_frac + alt_frac;
        let cum_m = het_frac + alt_frac + miss_frac;
        assert!(cum_m <= 1.0 + 1e-9);
        for s in 0..total_samples {
            // Uniform u64 -> [0, 1)
            let r = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
            if r < cum_h {
                hets.push(s);
            } else if r < cum_a {
                alts.push(s);
            } else if r < cum_m {
                miss.push(s);
            }
            classes.insert(s);
        }
        (hets, alts, miss)
    }

    #[test]
    fn cached_equals_canonical_no_missing_small() {
        let g1 = variant("v1", &[0, 1, 2, 3], &[4, 5], &[]);
        let g2 = variant("v2", &[1, 3, 5], &[0, 7], &[]);
        assert_bit_identical("no_missing_small", &g1, &g2, 20);
    }

    #[test]
    fn cached_equals_canonical_one_sided_missing() {
        let g1 = variant("v1", &[0, 1, 2], &[3, 4], &[]);
        let g2 = variant("v2", &[5, 6], &[1, 2], &[0, 3, 9]);
        assert_bit_identical("one_sided_missing", &g1, &g2, 20);
        // And the reverse argument order, to cover the asymmetric h_i_m_j
        // / a_i_m_j accounting.
        assert_bit_identical("one_sided_missing_swapped", &g2, &g1, 20);
    }

    #[test]
    fn cached_equals_canonical_both_sided_missing() {
        let g1 = variant("v1", &[0, 1, 2], &[3, 4], &[7, 8]);
        let g2 = variant("v2", &[5, 6], &[1, 2], &[0, 3, 9]);
        assert_bit_identical("both_sided_missing", &g1, &g2, 20);
    }

    #[test]
    fn cached_equals_canonical_overlapping_missing() {
        let g1 = variant("v1", &[0, 1], &[2, 3], &[10, 11, 12, 13]);
        let g2 = variant("v2", &[4, 5], &[6, 7], &[10, 11, 14, 15]);
        assert_bit_identical("overlapping_missing", &g1, &g2, 20);
    }

    #[test]
    fn cached_equals_canonical_fully_missing_short_circuit() {
        // n_valid < 2 -> both kernels short-circuit to 0.0.
        let g1 = variant("v1", &[], &[], &(0..20).collect::<Vec<_>>());
        let g2 = variant("v2", &[0], &[1], &[]);
        assert_bit_identical("fully_missing_g1", &g1, &g2, 20);
    }

    #[test]
    fn cached_equals_canonical_constant_variant() {
        // MAC=0 / no hets, no alts -> denom collapses to 0.0 -> kernel returns 0.0.
        let g1 = variant("v1", &[], &[], &[]);
        let g2 = variant("v2", &[1, 2, 3], &[0], &[]);
        assert_bit_identical("constant_v1", &g1, &g2, 20);
    }

    #[test]
    fn cached_equals_canonical_total_samples_zero() {
        // Both kernels short-circuit on total_samples < 2.
        let g1 = variant("v1", &[], &[], &[]);
        let g2 = variant("v2", &[], &[], &[]);
        assert_bit_identical("zero_samples", &g1, &g2, 0);
        assert_bit_identical("one_sample", &g1, &g2, 1);
    }

    #[test]
    fn cached_equals_canonical_dense_bitset_missing_free() {
        // ~6 K hets and ~6 K alts force the roaring bitmap into bitset
        // containers, exercising the dense AVX2/popcount path inside
        // and_cardinality on the missing-free fast path.
        let total = 100_000u32;
        let (h1, a1, _) = random_partition(0xA1, total, 0.05, 0.05, 0.0);
        let (h2, a2, _) = random_partition(0xB2, total, 0.07, 0.04, 0.0);
        let g1 = variant("v1", &h1, &a1, &[]);
        let g2 = variant("v2", &h2, &a2, &[]);
        // Sanity: triggered the fast path.
        assert_eq!(g1.missings.cardinality(), 0);
        assert_eq!(g2.missings.cardinality(), 0);
        assert_bit_identical("dense_bitset_missing_free", &g1, &g2, total);
    }

    #[test]
    fn cached_equals_canonical_dense_bitset_with_missing() {
        // Same scale but with ~1 % missingness on both sides — exercises
        // the slow path on bitset containers.
        let total = 100_000u32;
        let (h1, a1, m1) = random_partition(0xC3, total, 0.04, 0.04, 0.01);
        let (h2, a2, m2) = random_partition(0xD4, total, 0.05, 0.03, 0.01);
        let g1 = variant("v1", &h1, &a1, &m1);
        let g2 = variant("v2", &h2, &a2, &m2);
        assert!(g1.missings.cardinality() > 0 && g2.missings.cardinality() > 0);
        assert_bit_identical("dense_bitset_with_missing", &g1, &g2, total);
    }

    #[test]
    fn cached_equals_canonical_random_sweep() {
        // Mixed sweep across containers, missing patterns, and sizes.
        let total = 1_024u32;
        let configs = [
            (0.10, 0.05, 0.00),
            (0.05, 0.10, 0.02),
            (0.20, 0.20, 0.05),
            (0.40, 0.10, 0.10),
            (0.01, 0.01, 0.00),
        ];
        for (i, &(h, a, m)) in configs.iter().enumerate() {
            let (h1v, a1v, m1v) = random_partition((i as u64) * 17 + 1, total, h, a, m);
            for (j, &(h2_f, a2_f, m2_f)) in configs.iter().enumerate() {
                let (h2v, a2v, m2v) =
                    random_partition((j as u64) * 31 + 2, total, h2_f, a2_f, m2_f);
                let g1 = variant("v1", &h1v, &a1v, &m1v);
                let g2 = variant("v2", &h2v, &a2v, &m2v);
                assert_bit_identical(&format!("sweep_i={i}_j={j}"), &g1, &g2, total);
            }
        }
    }

    /// Allele-flip a variant (`x -> 2-x`): swap hom-alt and hom-ref, leave hets
    /// and missings unchanged. Hom-ref is the complement of het/alt/miss within
    /// `[0, total)`, so the flipped `encoded_homs` is exactly that complement.
    /// This models the per-variant recode between storage tiers (Tier A/B store
    /// minor/REF homs in the `encoded_homs` slot) that decode would reverse.
    fn flip_variant(g: &ETXRoaringGenotype, total: u32) -> ETXRoaringGenotype {
        let mut occupied = g.hets.clone();
        occupied.or_inplace(&g.encoded_homs);
        occupied.or_inplace(&g.missings);
        let mut hom_ref = Bitmap::from_range(0..total);
        hom_ref.andnot_inplace(&occupied);
        let mut flipped = ETXRoaringGenotype::new(format!("{}_flip", g.variant_id));
        flipped.hets = g.hets.clone();
        flipped.encoded_homs = hom_ref;
        flipped.missings = g.missings.clone();
        flipped
    }

    /// LD r² and unsigned |D'| are invariant to per-variant allele flips.
    ///
    /// The LD kernels read only the `hets`/`encoded_homs`/`missings` bitmaps
    /// and never the `ref`/`alt` labels or orientation flags, so raw Tier A/B
    /// storage produces identical LD to decoded parquet-ALT bitmaps. r² is a
    /// squared correlation (invariant under `x -> 2-x`) and D' here is returned
    /// as |D|/D_max (magnitude), which is also flip-invariant. Invariance is
    /// mathematical; the assertion tolerates sub-ULP floating-point drift from
    /// the different `p_a`/`p_b`/`d_max` evaluation order under a flip.
    ///
    /// Caveat: this holds because `d_prime` is unsigned. A future signed-D'
    /// consumer (e.g. D'-aware clumping) would be orientation-sensitive.
    #[test]
    fn ld_metrics_invariant_under_allele_flip() {
        const TOL: f64 = 1e-12;
        let total = 1_024u32;
        let configs = [
            (0.10, 0.05, 0.00),
            (0.05, 0.10, 0.02),
            (0.20, 0.20, 0.05),
            (0.40, 0.10, 0.10),
            (0.01, 0.03, 0.01),
        ];
        for (i, &(h, a, m)) in configs.iter().enumerate() {
            let (h1v, a1v, m1v) = random_partition((i as u64) * 17 + 1, total, h, a, m);
            for (j, &(h2_f, a2_f, m2_f)) in configs.iter().enumerate() {
                let (h2v, a2v, m2v) =
                    random_partition((j as u64) * 31 + 2, total, h2_f, a2_f, m2_f);
                let g1 = variant("v1", &h1v, &a1v, &m1v);
                let g2 = variant("v2", &h2v, &a2v, &m2v);
                let g1f = flip_variant(&g1, total);
                let g2f = flip_variant(&g2, total);

                let (r2, d) = calculate_ld_metrics(&g1, &g2, total);
                // Flip either side, or both — all must match the unflipped LD.
                for (label, a, b) in [
                    ("flip_a", &g1f, &g2),
                    ("flip_b", &g1, &g2f),
                    ("flip_both", &g1f, &g2f),
                ] {
                    let (r2_f, d_f) = calculate_ld_metrics(a, b, total);
                    assert!(
                        (r2 - r2_f).abs() <= TOL,
                        "{label} i={i} j={j}: r2 {r2:?} != {r2_f:?}"
                    );
                    assert!(
                        (d - d_f).abs() <= TOL,
                        "{label} i={i} j={j}: |D'| {d:?} != {d_f:?}"
                    );
                }
            }
        }
    }

    /// Per-variant ALT allele frequency over jointly-observed (non-missing)
    /// samples: `(het + 2·alt) / (2·(total - miss))`.
    fn alt_allele_freq(g: &ETXRoaringGenotype, total: u32) -> f64 {
        let (h, a, m) = aggregates(g);
        let observed = total as u64 - m;
        if observed == 0 {
            return 0.0;
        }
        (h as f64 + 2.0 * a as f64) / (2.0 * observed as f64)
    }

    /// The minor-allele-referenced sign is stable under single-locus REF/ALT
    /// flips, unlike the raw ALT-referenced [`LdSign`].
    ///
    /// Flipping one locus inverts the ALT-referenced covariance sign, but it
    /// also swaps which allele is "minor" at that locus, so the
    /// minor-referenced sign is unchanged (as long as the flip does not carry
    /// an allele frequency across `0.5`). This is the direction property that
    /// `window_dprime_minor` relies on.
    #[test]
    fn minor_referenced_sign_invariant_under_allele_flip() {
        let total = 1_024u32;
        // Frequencies chosen so ALT stays the minor allele (< 0.5) on both
        // sides before and after a flip only changes the *label*, not which is
        // minor — the flip helper rebuilds the complement so post-flip ALT
        // frequency crosses 0.5, exercising the re-reference.
        let configs = [
            (0.10, 0.05, 0.00),
            (0.05, 0.10, 0.02),
            (0.20, 0.05, 0.05),
            (0.08, 0.02, 0.01),
        ];
        for (i, &(h, a, m)) in configs.iter().enumerate() {
            let (h1v, a1v, m1v) = random_partition((i as u64) * 17 + 1, total, h, a, m);
            for (j, &(h2_f, a2_f, m2_f)) in configs.iter().enumerate() {
                let (h2v, a2v, m2v) =
                    random_partition((j as u64) * 31 + 2, total, h2_f, a2_f, m2_f);
                let g1 = variant("v1", &h1v, &a1v, &m1v);
                let g2 = variant("v2", &h2v, &a2v, &m2v);
                let g1f = flip_variant(&g1, total);
                let g2f = flip_variant(&g2, total);

                let (_, _, sign) = calculate_ld_metrics_signed(&g1, &g2, total);
                let minor =
                    sign.minor_referenced(alt_allele_freq(&g1, total), alt_allele_freq(&g2, total));

                for (label, a, b) in [
                    ("flip_a", &g1f, &g2),
                    ("flip_b", &g1, &g2f),
                    ("flip_both", &g1f, &g2f),
                ] {
                    let (_, _, sign_f) = calculate_ld_metrics_signed(a, b, total);
                    let minor_f = sign_f
                        .minor_referenced(alt_allele_freq(a, total), alt_allele_freq(b, total));
                    assert_eq!(
                        minor, minor_f,
                        "{label} i={i} j={j}: minor-referenced sign changed under flip \
                         ({minor:?} != {minor_f:?})"
                    );
                }
            }
        }
    }

    /// The tie at ALT frequency exactly `0.5` keeps ALT as the minor allele,
    /// so no per-locus flip is applied.
    #[test]
    fn minor_referenced_tie_keeps_alt_as_minor() {
        // exactly 0.5 on locus a, clearly minor on locus b.
        assert_eq!(
            LdSign::Positive.minor_referenced(0.5, 0.10),
            LdSign::Positive
        );
        assert_eq!(
            LdSign::Negative.minor_referenced(0.5, 0.10),
            LdSign::Negative
        );
        // ALT major on locus a (> 0.5) inverts once.
        assert_eq!(
            LdSign::Positive.minor_referenced(0.90, 0.10),
            LdSign::Negative
        );
        // ALT major on both loci inverts twice -> unchanged.
        assert_eq!(
            LdSign::Positive.minor_referenced(0.90, 0.80),
            LdSign::Positive
        );
        // Zero stays zero regardless of frequencies.
        assert_eq!(LdSign::Zero.minor_referenced(0.90, 0.10), LdSign::Zero);
    }

    #[test]
    fn alt_referenced_inverts_on_odd_number_of_flips() {
        // No locus flipped -> unchanged (original ALT == stored slot).
        assert_eq!(
            LdSign::Positive.alt_referenced(false, false),
            LdSign::Positive
        );
        assert_eq!(
            LdSign::Negative.alt_referenced(false, false),
            LdSign::Negative
        );
        // Exactly one locus flipped -> inverts.
        assert_eq!(
            LdSign::Positive.alt_referenced(true, false),
            LdSign::Negative
        );
        assert_eq!(
            LdSign::Negative.alt_referenced(false, true),
            LdSign::Positive
        );
        // Both loci flipped -> two inversions cancel.
        assert_eq!(
            LdSign::Positive.alt_referenced(true, true),
            LdSign::Positive
        );
        // Zero stays zero regardless of flips.
        assert_eq!(LdSign::Zero.alt_referenced(true, false), LdSign::Zero);
    }

    #[test]
    fn alt_referenced_is_identity_when_stored_slot_is_alt() {
        // A STANDARD (non-encoded) dataset never complements, so alt_referenced
        // is a no-op and the stored sign is already original-ALT-referenced.
        for sign in [LdSign::Positive, LdSign::Negative, LdSign::Zero] {
            assert_eq!(sign.alt_referenced(false, false), sign);
        }
    }
}
