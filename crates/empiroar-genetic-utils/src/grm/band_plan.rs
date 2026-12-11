//! Deterministic sample-axis band plan for the tiled (scatter/gather) dense GRM.
//!
//! The dense GRM `A_jk = (1/M) Σ_i z_ij z_ik` is tileable along the sample
//! (row) axis: any contiguous band of rows `[row_start, row_end) × all columns`
//! is computable independently by streaming all markers once. This module turns
//! `(n_samples, grm_band_rows, grm_part)` into the concrete set of row bands a
//! given process is responsible for, and defines the lower-triangle emission
//! rule that guarantees the union of all parts covers every lower-triangle cell
//! exactly once (no duplicates, no gaps).
//!
//! Two independent knobs:
//! - `grm_band_rows` bounds peak memory: each band materializes a `band × n`
//!   accumulator (`8·band·n` bytes), never the full `n×n`.
//! - `grm_part = (P, K)` selects a contiguous, balanced subset of the sample
//!   rows for part `P` of `K`, so `K` independent jobs (possibly on different
//!   machines) each own a disjoint row range. Absent ⇒ a single part `1/1` that
//!   owns all rows (still internally sub-banded by `grm_band_rows`).

use crate::grm::entities::GrmError;

/// A contiguous half-open row range `[start, end)` (0-based sample indices in
/// the analysis `sample_ids` order) that one band accumulator covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BandRange {
    pub start: usize,
    pub end: usize,
}

impl BandRange {
    #[inline]
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

/// The set of sample-row bands a single part is responsible for computing and
/// writing. `part`/`num_parts` are 1-based and echo the requested `--grm-part`
/// (defaulting to `1`/`1`). `bands` are the `grm_band_rows`-sized sub-bands of
/// this part's contiguous row range, in ascending order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BandPlan {
    pub part: usize,
    pub num_parts: usize,
    pub bands: Vec<BandRange>,
}

impl BandPlan {
    /// The contiguous row range `[row_start, row_end)` owned by this part
    /// across all its bands (empty when the part owns no rows).
    ///
    /// Test-only: the production paths iterate `bands` directly, so this
    /// aggregate view exists to assert the part-balance invariant.
    #[cfg(test)]
    fn part_row_range(&self) -> BandRange {
        match (self.bands.first(), self.bands.last()) {
            (Some(first), Some(last)) => BandRange {
                start: first.start,
                end: last.end,
            },
            _ => BandRange { start: 0, end: 0 },
        }
    }
}

/// Split `n_samples` rows into a plan for part `P` of `K`, sub-banded by
/// `grm_band_rows`.
///
/// Partitioning strategy (deterministic, balanced): the `n` rows are divided
/// into `K` contiguous parts whose sizes differ by at most one row (the first
/// `n % K` parts get one extra row). Part `P` then sub-splits its own row range
/// into bands of at most `grm_band_rows`. This keeps parts balanced and their
/// row ranges disjoint and gap-free, so the union across `P = 1..=K` is exactly
/// `[0, n)`.
///
/// `grm_part = None` is treated as `Some((1, 1))`.
pub fn plan_bands(
    n_samples: usize,
    grm_band_rows: usize,
    grm_part: Option<(usize, usize)>,
) -> Result<BandPlan, GrmError> {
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
    if grm_band_rows == 0 {
        return Err(GrmError::InvalidInput(
            "grm-band-rows must be >= 1".to_string(),
        ));
    }

    let (row_start, row_end) = part_row_range(n_samples, part, num_parts);

    let mut bands = Vec::new();
    let mut start = row_start;
    while start < row_end {
        let end = (start + grm_band_rows).min(row_end);
        bands.push(BandRange { start, end });
        start = end;
    }

    Ok(BandPlan {
        part,
        num_parts,
        bands,
    })
}

/// The contiguous `[row_start, row_end)` range owned by part `P` of `K` over
/// `n` rows, balanced so part sizes differ by at most one row. `P` is 1-based.
fn part_row_range(n: usize, part: usize, num_parts: usize) -> (usize, usize) {
    let base = n / num_parts;
    let remainder = n % num_parts;
    // Parts are 1-based; convert to 0-based index for the arithmetic. The first
    // `remainder` parts carry one extra row.
    let p0 = part - 1;
    let extra_before = p0.min(remainder);
    let start = p0 * base + extra_before;
    let this_size = base + if p0 < remainder { 1 } else { 0 };
    let end = (start + this_size).min(n);
    (start.min(n), end)
}

/// Whether cell `(i, j)` (0-based, lower triangle `j <= i`) belongs to the row
/// band `[start, end)`. Columns always span `0..=i`, so a band owns every
/// lower-triangle cell whose **row** falls in the band. The diagonal cell
/// `(i, i)` belongs to the band that owns row `i`. This is the invariant that
/// makes the union across all bands a disjoint cover of the full lower
/// triangle.
///
/// Test-only: the production code derives ownership from the disjoint band
/// ranges themselves, so this exists to assert the invariant explicitly.
#[cfg(test)]
#[inline]
fn band_owns_row(band: &BandRange, i: usize) -> bool {
    i >= band.start && i < band.end
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Collect every row band from every part, in P order, into one Vec.
    fn all_bands(n: usize, band_rows: usize, k: usize) -> Vec<BandRange> {
        let mut out = Vec::new();
        for p in 1..=k {
            let plan = plan_bands(n, band_rows, Some((p, k))).unwrap();
            assert_eq!(plan.part, p);
            assert_eq!(plan.num_parts, k);
            out.extend(plan.bands);
        }
        out
    }

    /// The union of all parts' bands must tile [0, n) exactly once: contiguous,
    /// gap-free, no overlap, covering every row.
    fn assert_disjoint_cover(n: usize, band_rows: usize, k: usize) {
        let bands = all_bands(n, band_rows, k);
        let mut expected = 0usize;
        for b in &bands {
            assert!(!b.is_empty(), "empty band emitted: {b:?}");
            assert!(b.len() <= band_rows, "band exceeds band_rows: {b:?}");
            assert_eq!(
                b.start, expected,
                "gap/overlap at {b:?}, expected start {expected}"
            );
            expected = b.end;
        }
        assert_eq!(expected, n, "bands did not cover all {n} rows");
    }

    #[test]
    fn single_part_covers_all_rows() {
        let plan = plan_bands(10, 4, None).unwrap();
        assert_eq!(plan.part, 1);
        assert_eq!(plan.num_parts, 1);
        assert_eq!(
            plan.bands,
            vec![
                BandRange { start: 0, end: 4 },
                BandRange { start: 4, end: 8 },
                BandRange { start: 8, end: 10 },
            ]
        );
    }

    #[test]
    fn disjoint_cover_holds_across_partition_counts() {
        // Exercise ragged sizes, band boundaries straddling part boundaries,
        // K > n, and band_rows of 1 / mid / >= n.
        for &n in &[1usize, 2, 5, 7, 10, 13, 64, 100] {
            for &band_rows in &[1usize, 3, 8, n.max(1), n.max(1) + 5] {
                for &k in &[1usize, 2, 3, 5, n.max(1), n.max(1) + 3] {
                    assert_disjoint_cover(n, band_rows, k);
                }
            }
        }
    }

    #[test]
    fn parts_are_balanced_within_one_row() {
        // n=10, K=3 => sizes 4,3,3.
        let sizes: Vec<usize> = (1..=3)
            .map(|p| {
                plan_bands(10, 100, Some((p, 3)))
                    .unwrap()
                    .part_row_range()
                    .len()
            })
            .collect();
        assert_eq!(sizes, vec![4, 3, 3]);
    }

    #[test]
    fn empty_part_when_k_exceeds_n() {
        // n=2, K=5 => parts 1,2 own one row each; parts 3,4,5 own nothing.
        assert_eq!(plan_bands(2, 4, Some((1, 5))).unwrap().bands.len(), 1);
        assert_eq!(plan_bands(2, 4, Some((2, 5))).unwrap().bands.len(), 1);
        assert!(plan_bands(2, 4, Some((3, 5))).unwrap().bands.is_empty());
        assert!(plan_bands(2, 4, Some((5, 5))).unwrap().bands.is_empty());
    }

    #[test]
    fn rejects_invalid_part_spec() {
        assert!(plan_bands(10, 4, Some((0, 3))).is_err());
        assert!(plan_bands(10, 4, Some((4, 3))).is_err());
        assert!(plan_bands(10, 4, Some((1, 0))).is_err());
        assert!(plan_bands(10, 0, Some((1, 1))).is_err());
    }

    #[test]
    fn band_owns_row_matches_range() {
        let b = BandRange { start: 4, end: 8 };
        assert!(!band_owns_row(&b, 3));
        assert!(band_owns_row(&b, 4));
        assert!(band_owns_row(&b, 7));
        assert!(!band_owns_row(&b, 8));
    }
}
