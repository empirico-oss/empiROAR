//! The ingestion seam: [`SumstatSource`] and the filter it is asked about.

use std::collections::HashSet;
use std::ops::RangeInclusive;
use std::sync::Arc;

use crate::error::SumstatError;
use crate::row::{SumstatRow, VariantPValue};

/// Which variants a caller wants from a source.
///
/// Deliberately a value object the source *asks*, not a closure the source
/// calls: a parquet-backed source needs to inspect the criteria to prune whole
/// files by Hive partition before opening any of them, which an opaque predicate
/// would prevent. So the filter answers questions at three granularities, and
/// which criteria are visible at each is what decides how much work a reader can
/// skip:
///
/// - **Per file**, before it is opened: [`VariantFilter::admits_chromosome`]
///   against a `chrom=` path segment.
/// - **Per row group**, from parquet min/max statistics:
///   [`VariantFilter::admits_locus`], plus [`VariantFilter::max_p_value`] and
///   [`VariantFilter::position_range`] read directly. Note that
///   [`VariantFilter::ids`] is *not* usable here — there is no row-group
///   statistic for set membership, which is why the position range exists.
/// - **Per row**, after decoding: [`VariantFilter::admits`].
///
/// An empty filter admits everything; each criterion added narrows the set
/// (they are ANDed).
#[derive(Debug, Clone, Default)]
pub struct VariantFilter {
    ids: Option<HashSet<Arc<str>>>,
    chromosomes: Option<HashSet<Arc<str>>>,
    max_p_value: Option<f64>,
    positions: Option<RangeInclusive<u32>>,
}

impl VariantFilter {
    /// Admits every variant in the source.
    pub fn all() -> Self {
        VariantFilter::default()
    }

    /// Restrict to an explicit variant-id set — the instrument-loading path.
    pub fn with_ids<I, S>(mut self, ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<Arc<str>>,
    {
        self.ids = Some(ids.into_iter().map(Into::into).collect());
        self
    }

    /// Restrict to a chromosome set. Sources use this to skip `chrom=*`
    /// partitions without opening them.
    pub fn with_chromosomes<I, S>(mut self, chromosomes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<Arc<str>>,
    {
        self.chromosomes = Some(chromosomes.into_iter().map(Into::into).collect());
        self
    }

    /// Restrict to rows at or below `max_p_value` — the instrument-discovery
    /// path (`5e-8`). Inclusive, so a threshold expressed as the significance
    /// level itself keeps variants exactly at it.
    pub fn with_max_p_value(mut self, max_p_value: f64) -> Self {
        self.max_p_value = Some(max_p_value);
        self
    }

    /// Restrict to a closed base-pair interval — the *cis* window path, and the
    /// one criterion a parquet reader can answer from file metadata alone.
    ///
    /// # Why a range and not the id set
    ///
    /// [`VariantFilter::with_ids`] already narrows an instrument load to a few
    /// hundred variants, but a reader cannot use it to skip anything without
    /// decoding: parquet keeps per-row-group min/max **statistics**, and there is
    /// no statistic for "is this id in that set". `position` has one. So a caller
    /// who knows the window — every *cis* analysis does, and so does any run
    /// restricted to a locus — lets the reader discard whole row groups before
    /// decoding a single value, which the id set alone cannot do however small it
    /// is.
    ///
    /// Inclusive at both ends, matching [`VariantFilter::with_max_p_value`]'s
    /// inclusivity: a window stated as a variant's own position keeps that
    /// variant. An empty or inverted range (`start > end`) admits nothing, which
    /// is what `RangeInclusive::contains` already reports, so it needs no special
    /// case here.
    pub fn with_position_range(mut self, positions: RangeInclusive<u32>) -> Self {
        self.positions = Some(positions);
        self
    }

    /// The requested id set, for readers that can push it down.
    pub fn ids(&self) -> Option<&HashSet<Arc<str>>> {
        self.ids.as_ref()
    }

    /// The requested chromosome set, for Hive-partition pruning.
    pub fn chromosomes(&self) -> Option<&HashSet<Arc<str>>> {
        self.chromosomes.as_ref()
    }

    pub fn max_p_value(&self) -> Option<f64> {
        self.max_p_value
    }

    /// The requested base-pair window, for readers that can skip row groups by
    /// their `position` statistics.
    pub fn position_range(&self) -> Option<&RangeInclusive<u32>> {
        self.positions.as_ref()
    }

    /// True when a `chrom=<value>` partition could contain admitted rows.
    /// Checked before a file is opened, so it must not consult row-level state.
    pub fn admits_chromosome(&self, chrom: &str) -> bool {
        match &self.chromosomes {
            // Hashed, not scanned: `Arc<str>: Borrow<str>` and `Hash for Arc<T>`
            // delegates to the inner value, so `contains` on a `&str` is exact.
            Some(allowed) => allowed.contains(chrom),
            None => true,
        }
    }

    /// True when a `chrom`/`position` pair could carry admitted rows.
    ///
    /// The cheap half of [`VariantFilter::admits`]: everything answerable from a
    /// variant's *locus* rather than its statistics, which is exactly the subset
    /// a parquet reader can evaluate against row-group min/max metadata before
    /// decoding. Split out so the reader's pruning and the per-row admission
    /// cannot disagree about what a window means — the failure mode being a
    /// reader that skips a row group the row filter would have kept, which loses
    /// instruments silently.
    pub fn admits_locus(&self, chrom: &str, position: u32) -> bool {
        self.admits_chromosome(chrom)
            && self
                .positions
                .as_ref()
                .is_none_or(|window| window.contains(&position))
    }

    /// True when a fully-read row survives every criterion.
    ///
    /// Called once per row of every source, so the membership checks are hashed
    /// rather than scanned: at 500 instrument ids over 1M rows, scanning the set
    /// cost 453 ns/row against 15.9 ns/row hashed (28x), and the scan grows
    /// linearly with the instrument-set size while the hash does not. That
    /// measurement mixed hits and misses evenly; a real instrument filter misses
    /// on almost every row of the source, and a miss is the case that pays the
    /// *full* scan, so the production gap is wider than the benchmark's.
    pub fn admits(&self, variant_id: &str, chrom: &str, position: u32, p_value: f64) -> bool {
        if !self.admits_locus(chrom, position) {
            return false;
        }
        if let Some(ids) = &self.ids {
            if !ids.contains(variant_id) {
                return false;
            }
        }
        if let Some(max_p) = self.max_p_value {
            // A non-finite p-value fails a threshold rather than passing it: an
            // unusable statistic is not evidence of significance. Tested
            // explicitly, because a bare `p_value > max_p` would admit NaN.
            if !p_value.is_finite() || p_value > max_p {
                return false;
            }
        }
        true
    }
}

/// A readable set of summary statistics for one trait.
///
/// Implementors in this workspace read empiroar GWAS and meta-analysis parquet.
/// The trait is the extension point for external formats (delimited text, GWAS
/// Catalog harmonized, REGENIE): those are additive implementors, and nothing
/// downstream of this trait changes when one arrives.
///
/// Two read paths, because discovery and loading have opposite shapes — see the
/// crate-level docs.
pub trait SumstatSource: Send + Sync {
    /// Stable identifier for the trait this source exposes. Used as the
    /// `exposure_id` / `outcome_id` in results and partition paths, so it must
    /// be stable across runs.
    fn trait_id(&self) -> &str;

    /// Full canonical rows for every variant `filter` admits.
    ///
    /// Rows are guaranteed weightable ([`SumstatRow::is_weightable`]); rows that
    /// are not are dropped here rather than surfaced, because a source is the
    /// only layer that can explain *why* one was unusable.
    fn load(&self, filter: &VariantFilter) -> Result<Vec<SumstatRow>, SumstatError>;

    /// Variant id, chromosome, position, and p-value only.
    fn scan(&self, filter: &VariantFilter) -> Result<Vec<VariantPValue>, SumstatError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_filter_admits_everything() {
        let filter = VariantFilter::all();
        assert!(filter.admits("1:100:A:G", "1", 100, 0.9));
        assert!(filter.admits_chromosome("22"));
        assert!(filter.admits_locus("22", 0));
        assert!(filter.admits_locus("22", u32::MAX));
    }

    #[test]
    fn criteria_are_anded() {
        let filter = VariantFilter::all()
            .with_ids(["1:100:A:G", "2:200:C:T"])
            .with_chromosomes(["1"])
            .with_max_p_value(5e-8);

        assert!(filter.admits("1:100:A:G", "1", 100, 1e-9));
        // Right id and p-value, wrong chromosome.
        assert!(!filter.admits("2:200:C:T", "2", 200, 1e-9));
        // Right chromosome and p-value, absent id.
        assert!(!filter.admits("1:999:A:G", "1", 999, 1e-9));
        // Right id and chromosome, p-value above the threshold.
        assert!(!filter.admits("1:100:A:G", "1", 100, 1e-3));
    }

    /// The threshold is inclusive, so passing the significance level itself
    /// keeps variants exactly at it.
    #[test]
    fn the_p_value_threshold_is_inclusive() {
        let filter = VariantFilter::all().with_max_p_value(5e-8);
        assert!(filter.admits("1:100:A:G", "1", 100, 5e-8));
        assert!(!filter.admits("1:100:A:G", "1", 100, 5.1e-8));
    }

    /// Both ends of a window are inclusive, matching the p-value threshold: a
    /// window stated as a variant's own position keeps that variant.
    #[test]
    fn the_position_window_is_inclusive_at_both_ends() {
        let filter = VariantFilter::all().with_position_range(100..=200);
        assert!(filter.admits("1:100:A:G", "1", 100, 0.5));
        assert!(filter.admits("1:200:A:G", "1", 200, 0.5));
        assert!(!filter.admits("1:99:A:G", "1", 99, 0.5));
        assert!(!filter.admits("1:201:A:G", "1", 201, 0.5));
    }

    /// An inverted range admits nothing rather than silently meaning "everything"
    /// — the reading a `start > end` window would get from a naive
    /// `position >= start && position <= end` pair written the other way round.
    // The inverted range is the subject of the test, so clippy's warning that it
    // yields nothing is the property being asserted rather than a mistake.
    #[allow(clippy::reversed_empty_ranges)]
    #[test]
    fn an_inverted_position_window_admits_nothing() {
        let filter = VariantFilter::all().with_position_range(200..=100);
        for position in [99, 100, 150, 200, 201] {
            assert!(!filter.admits_locus("1", position), "{position}");
        }
    }

    /// The locus half must agree with the whole-row admission on everything it
    /// can see. A reader prunes row groups with `admits_locus` and then filters
    /// rows with `admits`, so a disagreement drops instruments with no error.
    #[test]
    fn locus_admission_agrees_with_row_admission_on_chrom_and_position() {
        let filter = VariantFilter::all()
            .with_chromosomes(["1", "2"])
            .with_position_range(100..=200);

        for (chrom, position) in [
            ("1", 99),
            ("1", 100),
            ("1", 200),
            ("1", 201),
            ("2", 150),
            ("3", 150),
        ] {
            // A p-value and id that pass unconditionally, so the only thing that
            // can differ between the two answers is the locus.
            assert_eq!(
                filter.admits_locus(chrom, position),
                filter.admits("id", chrom, position, 1e-9),
                "{chrom}:{position}"
            );
        }
    }

    /// A NaN p-value must fail a threshold. Finiteness is checked explicitly
    /// because a bare `p_value > max_p` comparison is false for NaN and would
    /// therefore admit it.
    #[test]
    fn a_non_finite_p_value_fails_the_threshold() {
        let filter = VariantFilter::all().with_max_p_value(5e-8);
        assert!(!filter.admits("1:100:A:G", "1", 100, f64::NAN));
        assert!(!filter.admits("1:100:A:G", "1", 100, f64::INFINITY));
    }

    /// Partition pruning must be answerable without a row, since it runs before
    /// any file is opened.
    #[test]
    fn chromosome_pruning_is_answerable_without_a_row() {
        let filter = VariantFilter::all().with_chromosomes(["1", "X"]);
        assert!(filter.admits_chromosome("1"));
        assert!(filter.admits_chromosome("X"));
        assert!(!filter.admits_chromosome("2"));
    }

    /// Exercises id membership at a size where the previous implementation's
    /// linear scan over the set was measurably expensive (500 ids over 1M rows
    /// cost 453 ns/row scanning versus 15.9 ns/row hashed — 28x). The assertions
    /// are on semantics, not timing: a timing assertion would be flaky in CI,
    /// and the thing that could actually break is hash-consistency between
    /// `Arc<str>` and `str`, which a large set exercises far better than a
    /// two-element one.
    #[test]
    fn a_large_id_set_admits_and_rejects_by_membership() {
        let ids: Vec<String> = (0..500).map(|i| format!("1:{i}:A:G")).collect();
        let filter = VariantFilter::all().with_ids(ids.iter().cloned());

        // Every member is admitted, including the first and last inserted.
        for (index, id) in ids.iter().enumerate() {
            assert!(
                filter.admits(id, "1", index as u32, 0.5),
                "{id} must be admitted"
            );
        }
        // A non-member that shares a prefix with members is still rejected.
        assert!(!filter.admits("1:500:A:G", "1", 500, 0.5));
        assert!(!filter.admits("1:0:A:T", "1", 0, 0.5));
    }

    #[test]
    fn pushdown_sets_are_visible_to_readers() {
        let filter = VariantFilter::all().with_ids(["1:100:A:G"]);
        assert_eq!(filter.ids().map(HashSet::len), Some(1));
        assert!(filter.chromosomes().is_none());
        assert!(filter.max_p_value().is_none());
        assert!(filter.position_range().is_none());

        let windowed = VariantFilter::all().with_position_range(100..=200);
        assert_eq!(windowed.position_range(), Some(&(100..=200)));
    }
}
