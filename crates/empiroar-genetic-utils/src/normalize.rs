//! Per-variant HWE normalization shared by the Gram (Pass A) and loadings
//! (Pass B) passes.
//!
//! The normalizer is deliberately **`m`-independent**: each called genotype is
//! centered by `mean_gt = 2p` and divided by `sd0 = sqrt(mean_gt*(2-mean_gt))`
//! (`= 2·sqrt(p(1-p))`). Missing genotypes map to `0.0` (mean-imputation after
//! centering). The global Hail `1/√m` factor is *not* applied here; the Gram
//! pass folds it in once as a `/(m/2)` scalar on the assembled `MᵀM`, which
//! keeps Pass A single-streaming (no need to know the post-filter `m` up front).
//!
//! See `gram.rs` for the proof that `x(Hail) = x(sd0)·sqrt(2/m)`, hence
//! `MᵀM(Hail) = (2/m)·G_raw(sd0)`.

use std::mem::MaybeUninit;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use ndarray::ArrayViewMut1;

/// Per-variant summary statistics over the `n`-sample subset.
#[derive(Debug, Clone, Copy)]
pub struct VariantStats {
    /// Allele count `= n_het + 2·n_hom_alt`.
    pub ac: u64,
    /// Number of non-missing samples.
    pub n_called: u64,
    /// Mean genotype over called samples (`= 2p`).
    pub mean_gt: f64,
    /// `m`-independent standard deviation `sqrt(mean_gt*(2-mean_gt))`.
    pub sd0: f64,
}

/// Count hets / hom-alts / missing for one variant over an `n`-sample subset
/// and derive `mean_gt` and `sd0`.
///
/// The genotype bitmaps are assumed to already be re-indexed into the dense
/// `[0, n)` subset space (which is what `plan_blocks(..).with_sample_filter` +
/// `process_block_from_metadata` produce).
#[inline]
pub fn compute_variant_stats(variant: &ETXRoaringGenotype, n_samples: usize) -> VariantStats {
    let n_het = variant.hets.cardinality();
    let n_hom_alt = variant.encoded_homs.cardinality();
    let n_missing = variant.missings.cardinality();
    let n_called = (n_samples as u64).saturating_sub(n_missing);
    let ac = n_het + 2 * n_hom_alt;
    let (mean_gt, sd0) = if n_called > 0 {
        let mean_gt = ac as f64 / n_called as f64;
        (mean_gt, (mean_gt * (2.0 - mean_gt)).max(0.0).sqrt())
    } else {
        (0.0, 0.0)
    };
    VariantStats {
        ac,
        n_called,
        mean_gt,
        sd0,
    }
}

/// A variant is retained iff it is polymorphic over the called samples:
/// `0 < ac < 2·n_called`. All-homozygous-reference (`ac == 0`),
/// all-homozygous-alternate (`ac == 2·n_called`), and all-missing
/// (`n_called == 0`) variants are dropped *before* `m` is counted.
#[inline]
pub fn is_polymorphic(stats: &VariantStats) -> bool {
    stats.n_called > 0 && stats.ac > 0 && stats.ac < 2 * stats.n_called && stats.sd0 > 0.0
}

/// The three `sd0`-normalized genotype values `(hom_ref, het, hom_alt)` for a
/// variant: `(gt - mean_gt) / sd0` for `gt ∈ {0, 1, 2}`. Single source of truth
/// for the normalization math shared by the initialized and uninitialized
/// column fillers.
#[inline]
fn normalized_values(stats: &VariantStats) -> (f64, f64, f64) {
    let inv_sd = 1.0 / stats.sd0;
    (
        (0.0 - stats.mean_gt) * inv_sd,
        (1.0 - stats.mean_gt) * inv_sd,
        (2.0 - stats.mean_gt) * inv_sd,
    )
}

/// Fill a dense `n`-length column with the `sd0`-normalized genotype:
/// `(gt - mean_gt) / sd0` for called samples, `0.0` for missing.
///
/// `column` must be zero-initialized by the caller (missing samples are left
/// at their incoming value, which the Gram pass relies on being `0.0`).
#[inline]
pub fn fill_normalized_column(
    column: &mut ArrayViewMut1<'_, f64>,
    variant: &ETXRoaringGenotype,
    stats: &VariantStats,
) {
    debug_assert!(
        stats.sd0 > 0.0,
        "fill_normalized_column on monomorphic variant"
    );
    let (hom_ref_value, het_value, hom_alt_value) = normalized_values(stats);

    // Default (hom-ref) for every sample; hets / hom-alts / missing override.
    column.fill(hom_ref_value);
    for idx in variant.hets.iter() {
        column[idx as usize] = het_value;
    }
    for idx in variant.encoded_homs.iter() {
        column[idx as usize] = hom_alt_value;
    }
    for idx in variant.missings.iter() {
        column[idx as usize] = 0.0;
    }
}

/// Like [`fill_normalized_column`] but writes into an **uninitialized** column,
/// so the caller can allocate the block matrix with `Array2::uninit` and skip
/// the redundant zero-initialization (every element is written exactly here:
/// hom-ref for all samples, then het/hom-alt/missing overrides).
///
/// # Safety invariant
/// Writes all `column.len()` elements, so the column is fully initialized on
/// return; callers may `assume_init` once every column has been filled.
#[inline]
pub fn fill_normalized_column_uninit(
    column: &mut ArrayViewMut1<'_, MaybeUninit<f64>>,
    variant: &ETXRoaringGenotype,
    stats: &VariantStats,
) {
    debug_assert!(
        stats.sd0 > 0.0,
        "fill_normalized_column_uninit on monomorphic variant"
    );
    let (hom_ref_value, het_value, hom_alt_value) = normalized_values(stats);

    // Default (hom-ref) for every sample; hets / hom-alts / missing override.
    column.fill(MaybeUninit::new(hom_ref_value));
    for idx in variant.hets.iter() {
        column[idx as usize] = MaybeUninit::new(het_value);
    }
    for idx in variant.encoded_homs.iter() {
        column[idx as usize] = MaybeUninit::new(hom_alt_value);
    }
    for idx in variant.missings.iter() {
        column[idx as usize] = MaybeUninit::new(0.0);
    }
}

/// Fill a dense `n`-length indicator column: `1.0` where the sample is called,
/// `0.0` where missing. Used to accumulate the per-pair co-observed count
/// matrix `C = OᵀO` for [`crate::entities::MissingnessMode::PerPair`].
#[inline]
pub fn fill_observed_column(column: &mut ArrayViewMut1<'_, f64>, variant: &ETXRoaringGenotype) {
    column.fill(1.0);
    for idx in variant.missings.iter() {
        column[idx as usize] = 0.0;
    }
}

/// Build a [`VariantStats`] from a known reference allele frequency `p`.
///
/// Used by PC projection: the reference center/scale (`mean_gt = 2p`,
/// `sd0 = sqrt(mean_gt*(2-mean_gt))`) is reconstructed from the persisted
/// reference `af` so query genotypes can be normalized with
/// [`fill_normalized_column`] exactly as the reference PCA did. `ac` and
/// `n_called` are not meaningful here (projection does not re-derive `p`) and
/// are left as `0`.
///
/// Returns `None` when `p` is not strictly in `(0, 1)`, mirroring Hail's
/// `pc_project` filter (`af > 0 & af < 1`) and the polymorphic guard.
#[inline]
pub fn stats_from_af(p: f64) -> Option<VariantStats> {
    if !(p > 0.0 && p < 1.0) {
        return None;
    }
    let mean_gt = 2.0 * p;
    let sd0 = (mean_gt * (2.0 - mean_gt)).max(0.0).sqrt();
    if sd0 <= 0.0 {
        return None;
    }
    Some(VariantStats {
        ac: 0,
        n_called: 0,
        mean_gt,
        sd0,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::Array1;

    #[test]
    fn stats_from_af_matches_compute_variant_stats() {
        // A variant with af = 0.375 (mean_gt = 0.75) built from explicit codes.
        // 8 samples: ac = 6, n_called = 8, mean_gt = 0.75.
        let v = geno("v", &[0, 1, 1, 2, 0, 1, 1, 0]);
        let direct = compute_variant_stats(&v, 8);
        assert_abs_diff_eq!(direct.mean_gt, 0.75, epsilon = 1e-12);

        let from_af = stats_from_af(direct.mean_gt / 2.0).expect("polymorphic");
        assert_abs_diff_eq!(from_af.mean_gt, direct.mean_gt, epsilon = 1e-12);
        assert_abs_diff_eq!(from_af.sd0, direct.sd0, epsilon = 1e-12);

        // The two stats produce identical normalized columns.
        let mut a = Array1::<f64>::zeros(8);
        let mut b = Array1::<f64>::zeros(8);
        fill_normalized_column(&mut a.view_mut(), &v, &direct);
        fill_normalized_column(&mut b.view_mut(), &v, &from_af);
        for i in 0..8 {
            assert_abs_diff_eq!(a[i], b[i], epsilon = 1e-12);
        }
    }

    #[test]
    fn stats_from_af_rejects_monomorphic_frequencies() {
        assert!(stats_from_af(0.0).is_none());
        assert!(stats_from_af(1.0).is_none());
        assert!(stats_from_af(-0.1).is_none());
        assert!(stats_from_af(1.5).is_none());
    }

    /// Build a genotype from per-sample codes: 0=hom-ref, 1=het, 2=hom-alt,
    /// -1=missing.
    pub(crate) fn geno(id: &str, codes: &[i8]) -> ETXRoaringGenotype {
        let mut g = ETXRoaringGenotype::new(id.to_string());
        for (i, &c) in codes.iter().enumerate() {
            let i = i as u32;
            match c {
                1 => {
                    g.hets.add(i);
                }
                2 => {
                    g.encoded_homs.add(i);
                }
                -1 => {
                    g.missings.add(i);
                }
                _ => {}
            }
        }
        g
    }

    #[test]
    fn normalization_matches_hand_computation() {
        // 4 samples: hom-ref, het, hom-alt, missing.
        let v = geno("chr1:100:A:G", &[0, 1, 2, -1]);
        let stats = compute_variant_stats(&v, 4);
        assert_eq!(stats.ac, 3); // 1 het + 2*1 hom-alt
        assert_eq!(stats.n_called, 3);
        assert_abs_diff_eq!(stats.mean_gt, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(stats.sd0, 1.0, epsilon = 1e-12); // sqrt(1*(2-1))

        let mut col = Array1::<f64>::zeros(4);
        fill_normalized_column(&mut col.view_mut(), &v, &stats);
        assert_abs_diff_eq!(col[0], -1.0, epsilon = 1e-12); // (0-1)/1
        assert_abs_diff_eq!(col[1], 0.0, epsilon = 1e-12); // (1-1)/1
        assert_abs_diff_eq!(col[2], 1.0, epsilon = 1e-12); // (2-1)/1
        assert_abs_diff_eq!(col[3], 0.0, epsilon = 1e-12); // missing -> 0
    }

    #[test]
    fn monomorphic_and_all_missing_variants_are_dropped() {
        let n = 4;
        // All hom-ref: ac = 0.
        assert!(!is_polymorphic(&compute_variant_stats(
            &geno("v", &[0, 0, 0, 0]),
            n
        )));
        // All hom-alt: ac = 2*n_called.
        assert!(!is_polymorphic(&compute_variant_stats(
            &geno("v", &[2, 2, 2, 2]),
            n
        )));
        // All missing: n_called = 0.
        assert!(!is_polymorphic(&compute_variant_stats(
            &geno("v", &[-1, -1, -1, -1]),
            n
        )));
        // Polymorphic.
        assert!(is_polymorphic(&compute_variant_stats(
            &geno("v", &[0, 1, 2, -1]),
            n
        )));
    }
}
