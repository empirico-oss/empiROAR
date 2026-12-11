//! Deterministic band-pair-grid partition for the tiled (scatter/gather) sparse
//! GRM.
//!
//! The sparse screen enumerates lower-triangle sample-band pairs `(a, b)` with
//! `a >= b`, where band index `a`/`b` runs over `0..n_bands` and
//! `n_bands = ceil(n_samples / band_size)`. Each band pair `(a, b)` is a fully
//! independent unit of screen work (one `Z_a · Z_bᵀ` GEMM), so the triangular
//! grid of `T = n_bands·(n_bands + 1) / 2` band pairs is the natural axis to
//! scatter across `K` parts.
//!
//! This module turns `(n_samples, band_size, grm_part = (P, K))` into:
//! - the concrete, disjoint subset of band pairs part `P` owns,
//! - the set of sample bands part `P` must load `Z` for (the union of the `a`
//!   and `b` indices of its band pairs), so a part fills `Z` only for the bands
//!   it touches (peak `~ #touched_bands · band · m_screen` rather than the full
//!   `n · m_screen`),
//! - the **diagonal bands** part `P` owns: a sample's self-relatedness
//!   (diagonal) must be emitted by exactly one part. We assign the diagonal for
//!   sample band `a` to whichever part owns the diagonal band pair `(a, a)`.
//!   Because the union of all parts' band pairs is exactly the full triangular
//!   grid (disjoint, gap-free), every diagonal band `(a, a)` is owned by exactly
//!   one part, so the union of parts covers every sample's diagonal once.
//!
//! Partition strategy (deterministic, balanced): the `T` triangular band pairs
//! are enumerated in a canonical order (`a` ascending, then `b` ascending for
//! each `a`) and split into `K` contiguous, balanced chunks whose sizes differ
//! by at most one pair (the first `T % K` parts get one extra pair). This keeps
//! parts balanced and their band-pair sets disjoint and gap-free, so the union
//! across `P = 1..=K` is exactly the full triangular grid.

use std::collections::BTreeSet;

use crate::grm::entities::GrmError;

/// A lower-triangle sample-band pair `(a, b)` with `a >= b` (0-based band
/// indices). Screening this pair computes `Z_a · Z_bᵀ` and thresholds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct BandPair {
    /// Row band index (`a >= b`).
    pub a: usize,
    /// Column band index.
    pub b: usize,
}

/// The set of band pairs a single sparse part is responsible for screening,
/// plus the derived sample-band and diagonal ownership.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreenPartPlan {
    /// The part index computed (1-based); echoes the requested `--grm-part`.
    pub part: usize,
    /// Total number of parts the run is split across.
    pub num_parts: usize,
    /// Number of sample bands the whole run is tiled into
    /// (`ceil(n_samples / band_size)`).
    pub n_bands: usize,
    /// Band height (`band_size`, clamped to `>= 1`); the last band may be
    /// shorter.
    pub band: usize,
    /// The band pairs this part owns, in canonical `(a, b)` order.
    pub band_pairs: Vec<BandPair>,
    /// The sample bands this part must load `Z` for (union of the `a` and `b`
    /// indices of `band_pairs`), ascending.
    pub touched_bands: Vec<usize>,
    /// The sample bands whose diagonal this part owns (bands `a` for which the
    /// diagonal pair `(a, a)` is in `band_pairs`), ascending.
    pub diagonal_bands: Vec<usize>,
}

impl ScreenPartPlan {
    /// The half-open sample-row range `[start, end)` covered by band index
    /// `band_idx` given this plan's `band` height and total `n_samples`.
    pub fn band_range(&self, band_idx: usize, n_samples: usize) -> (usize, usize) {
        let start = band_idx * self.band;
        let end = ((band_idx + 1) * self.band).min(n_samples);
        (start.min(n_samples), end)
    }
}

/// The number of lower-triangle band pairs for `n_bands` bands:
/// `n_bands·(n_bands + 1) / 2`.
fn triangular_count(n_bands: usize) -> usize {
    n_bands * (n_bands + 1) / 2
}

/// Enumerate the canonical global band-pair order: `a` ascending, then `b`
/// ascending in `0..=a`. Index `idx` into this order maps to a unique `(a, b)`.
///
/// This is a closed-form inverse of the triangular enumeration so we never
/// materialize the full `O(n_bands²)` list just to slice it: given a global
/// pair index `idx`, find the row `a` such that `a·(a+1)/2 <= idx <
/// (a+1)·(a+2)/2`, then `b = idx - a·(a+1)/2`.
fn pair_at(idx: usize) -> BandPair {
    // Solve a(a+1)/2 <= idx for the largest such a.
    // a ≈ floor((sqrt(8·idx + 1) - 1) / 2); correct for float error by nudging.
    let mut a = (((8.0 * idx as f64 + 1.0).sqrt() - 1.0) / 2.0) as usize;
    while (a + 1) * (a + 2) / 2 <= idx {
        a += 1;
    }
    while a * (a + 1) / 2 > idx {
        a -= 1;
    }
    let b = idx - a * (a + 1) / 2;
    BandPair { a, b }
}

/// Split the triangular band-pair grid into a plan for part `P` of `K`.
///
/// Returns the disjoint, balanced subset of band pairs part `P` owns, the
/// sample bands it must load, and the diagonal bands it owns. `grm_part = None`
/// is treated as `Some((1, 1))` (a single part owning the whole grid).
pub fn plan_screen_part(
    n_samples: usize,
    band_size: usize,
    grm_part: Option<(usize, usize)>,
) -> Result<ScreenPartPlan, GrmError> {
    let (part, num_parts) = grm_part.unwrap_or((1, 1));
    if num_parts == 0 {
        return Err(GrmError::InvalidInput(
            "grm-part K (number of parts) must be >= 1".to_string(),
        ));
    }
    if part == 0 || part > num_parts {
        return Err(GrmError::InvalidInput(format!(
            "grm-part P must satisfy 1 <= P <= K (got P={part}, K={num_parts})"
        )));
    }
    let band = band_size.max(1);
    let n_bands = n_samples.div_ceil(band);

    // Degenerate empty dataset: no bands, no pairs.
    if n_bands == 0 {
        return Ok(ScreenPartPlan {
            part,
            num_parts,
            n_bands,
            band,
            band_pairs: Vec::new(),
            touched_bands: Vec::new(),
            diagonal_bands: Vec::new(),
        });
    }

    let total = triangular_count(n_bands);
    // Balanced contiguous chunk of the canonical [0, total) pair order: the
    // first `total % num_parts` parts carry one extra pair.
    let base = total / num_parts;
    let remainder = total % num_parts;
    let p0 = part - 1;
    let extra_before = p0.min(remainder);
    let idx_start = p0 * base + extra_before;
    let this_size = base + if p0 < remainder { 1 } else { 0 };
    let idx_end = (idx_start + this_size).min(total);

    let mut band_pairs = Vec::with_capacity(idx_end.saturating_sub(idx_start));
    let mut touched: BTreeSet<usize> = BTreeSet::new();
    let mut diagonal: BTreeSet<usize> = BTreeSet::new();
    for idx in idx_start..idx_end {
        let bp = pair_at(idx);
        touched.insert(bp.a);
        touched.insert(bp.b);
        if bp.a == bp.b {
            diagonal.insert(bp.a);
        }
        band_pairs.push(bp);
    }

    Ok(ScreenPartPlan {
        part,
        num_parts,
        n_bands,
        band,
        band_pairs,
        touched_bands: touched.into_iter().collect(),
        diagonal_bands: diagonal.into_iter().collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Collect every band pair from every part, in P order.
    fn all_pairs(n_samples: usize, band_size: usize, k: usize) -> Vec<BandPair> {
        let mut out = Vec::new();
        for p in 1..=k {
            let plan = plan_screen_part(n_samples, band_size, Some((p, k))).unwrap();
            assert_eq!(plan.part, p);
            assert_eq!(plan.num_parts, k);
            out.extend(plan.band_pairs);
        }
        out
    }

    /// The canonical full triangular grid for `n_bands` bands.
    fn full_grid(n_bands: usize) -> BTreeSet<BandPair> {
        let mut g = BTreeSet::new();
        for a in 0..n_bands {
            for b in 0..=a {
                g.insert(BandPair { a, b });
            }
        }
        g
    }

    /// The union of all parts' band pairs must be exactly the triangular grid,
    /// each pair emitted exactly once (disjoint cover).
    fn assert_disjoint_cover(n_samples: usize, band_size: usize, k: usize) {
        let pairs = all_pairs(n_samples, band_size, k);
        let band = band_size.max(1);
        let n_bands = n_samples.div_ceil(band);
        // No duplicates.
        let unique: BTreeSet<BandPair> = pairs.iter().copied().collect();
        assert_eq!(
            unique.len(),
            pairs.len(),
            "duplicate band pair emitted across parts (n={n_samples}, band={band_size}, K={k})"
        );
        // Exactly the full grid.
        assert_eq!(
            unique,
            full_grid(n_bands),
            "band-pair union != full triangular grid (n={n_samples}, band={band_size}, K={k})"
        );
    }

    #[test]
    fn single_part_owns_full_grid() {
        // n=10, band=4 => 3 bands => 6 triangular pairs, all in one part.
        let plan = plan_screen_part(10, 4, None).unwrap();
        assert_eq!(plan.part, 1);
        assert_eq!(plan.num_parts, 1);
        assert_eq!(plan.n_bands, 3);
        assert_eq!(plan.band_pairs.len(), 6);
        assert_eq!(plan.touched_bands, vec![0, 1, 2]);
        assert_eq!(plan.diagonal_bands, vec![0, 1, 2]);
    }

    #[test]
    fn disjoint_cover_holds_across_partition_counts() {
        for &n in &[1usize, 2, 5, 7, 10, 13, 64, 100] {
            for &band in &[1usize, 3, 8, n.max(1), n.max(1) + 5] {
                let band_c = band.max(1);
                let n_bands = n.div_ceil(band_c);
                let total = triangular_count(n_bands);
                for &k in &[1usize, 2, 3, 5, total.max(1), total.max(1) + 3] {
                    assert_disjoint_cover(n, band, k);
                }
            }
        }
    }

    #[test]
    fn every_diagonal_band_owned_exactly_once() {
        // Across all parts, each diagonal band (a, a) must be owned by exactly
        // one part — this is what guarantees the diagonal is emitted once.
        for &n in &[1usize, 5, 10, 13, 50] {
            for &band in &[1usize, 3, 7, n.max(1)] {
                let band_c = band.max(1);
                let n_bands = n.div_ceil(band_c);
                for &k in &[1usize, 2, 3, n_bands.max(1), n_bands.max(1) + 2] {
                    let mut owners: Vec<usize> = Vec::new();
                    for p in 1..=k {
                        let plan = plan_screen_part(n, band, Some((p, k))).unwrap();
                        owners.extend(plan.diagonal_bands);
                    }
                    owners.sort_unstable();
                    let expected: Vec<usize> = (0..n_bands).collect();
                    assert_eq!(
                        owners, expected,
                        "diagonal band ownership != 0..n_bands once (n={n}, band={band}, K={k})"
                    );
                }
            }
        }
    }

    #[test]
    fn pair_at_matches_canonical_enumeration() {
        // pair_at is the closed-form inverse of the canonical (a asc, b asc)
        // enumeration; verify against a brute-force enumeration.
        let mut idx = 0usize;
        for a in 0..40usize {
            for b in 0..=a {
                assert_eq!(pair_at(idx), BandPair { a, b }, "idx={idx}");
                idx += 1;
            }
        }
    }

    #[test]
    fn parts_are_balanced_within_one_pair() {
        // n=13, band=3 => 5 bands => 15 pairs; K=4 => sizes 4,4,4,3.
        let sizes: Vec<usize> = (1..=4)
            .map(|p| {
                plan_screen_part(13, 3, Some((p, 4)))
                    .unwrap()
                    .band_pairs
                    .len()
            })
            .collect();
        assert_eq!(sizes, vec![4, 4, 4, 3]);
    }

    #[test]
    fn empty_part_when_k_exceeds_pairs() {
        // n=4, band=4 => 1 band => 1 pair; K=3 => part 1 owns it, 2 and 3 empty.
        assert_eq!(
            plan_screen_part(4, 4, Some((1, 3)))
                .unwrap()
                .band_pairs
                .len(),
            1
        );
        assert!(plan_screen_part(4, 4, Some((2, 3)))
            .unwrap()
            .band_pairs
            .is_empty());
        assert!(plan_screen_part(4, 4, Some((3, 3)))
            .unwrap()
            .band_pairs
            .is_empty());
    }

    #[test]
    fn rejects_invalid_part_spec() {
        assert!(plan_screen_part(10, 4, Some((0, 3))).is_err());
        assert!(plan_screen_part(10, 4, Some((4, 3))).is_err());
        assert!(plan_screen_part(10, 4, Some((1, 0))).is_err());
    }

    #[test]
    fn touched_bands_are_union_of_pair_indices() {
        // A part touches exactly the a/b indices of its band pairs.
        let plan = plan_screen_part(20, 4, Some((2, 3))).unwrap();
        let mut expected: BTreeSet<usize> = BTreeSet::new();
        for bp in &plan.band_pairs {
            expected.insert(bp.a);
            expected.insert(bp.b);
        }
        assert_eq!(plan.touched_bands, expected.into_iter().collect::<Vec<_>>());
    }
}
