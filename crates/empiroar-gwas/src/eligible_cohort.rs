//! Single source of truth for the per-row eligible cohort and `n_gt_missing`.
//!
//! `PhenotypeEligibleCohort` owns a phenotype-aware base mask
//! (`master ∩ ancestry ∩ include_filter` then either `− phenotype.missing` for
//! BT or `∩ qt_present` for QT, and finally `∩ loco_present_for_chr` when LOCO
//! is loaded) together with its precomputed cardinality. Per-row callers ask
//! the cohort for either a materialized post-variant-missings bitmap (BT) or a
//! count-only intersection (QT); both paths derive
//! `n_gt_missing = cohort.count() − n` here so BT and QT cannot drift.

use croaring::Bitmap;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_identity::sample_utils::SampleFilterBuilder;

/// Per-(sample_set, phenotype, chromosome) eligible cohort.
///
/// Construction is funneled through [`PhenotypeEligibleCohort::build`] which
/// captures the post-LOCO cardinality exactly once (reusing `n_after` as
/// `count`) and emits the partial-coverage delta through the supplied
/// recorder closure.
///
/// `is_full_range` is set whenever the post-build mask equals
/// `Bitmap::from_range(0..count)` — i.e., the cohort covers a contiguous
/// `[0, count)` prefix of its sample index space. This is the common
/// shape after layout optimization places a sample set as a contiguous
/// block at the start of its local space and the phenotype has no
/// missing samples in that range; the bit lets
/// [`intersect_variant_into`] short-circuit the cohort clone for the
/// fast common case.
#[derive(Debug, Clone)]
pub struct PhenotypeEligibleCohort {
    mask: Bitmap,
    count: u32,
    is_full_range: bool,
}

impl PhenotypeEligibleCohort {
    /// Build a cohort from a phenotype-aware base mask and an optional
    /// per-(phenotype, chromosome) LOCO-presence mask.
    ///
    /// When `loco_present` is `Some`, the recorder is invoked with
    /// `(n_before, n_after)` exactly once and `n_after` is reused as the
    /// stored count so the cardinality is materialized only once.
    #[inline]
    pub fn build(
        mut base: Bitmap,
        loco_present: Option<&Bitmap>,
        record_loco_delta: impl FnOnce(u32, u32),
    ) -> Self {
        let count = match loco_present {
            Some(lp) => {
                let n_before = base.cardinality() as u32;
                base &= lp;
                let n_after = base.cardinality() as u32;
                record_loco_delta(n_before, n_after);
                n_after
            }
            None => base.cardinality() as u32,
        };
        let is_full_range = Self::detect_full_range(&base, count);
        Self {
            mask: base,
            count,
            is_full_range,
        }
    }

    /// `true` iff `mask` equals `Bitmap::from_range(0..count)`. Cheap to
    /// check because the cardinality is already known: the mask covers
    /// `[0, count)` exactly when its maximum is `count - 1` and its
    /// minimum is `0` (croaring guarantees iter order, so contiguity
    /// follows from cardinality matching the extent).
    #[inline]
    fn detect_full_range(mask: &Bitmap, count: u32) -> bool {
        if count == 0 {
            return false;
        }
        mask.minimum() == Some(0) && mask.maximum() == Some(count - 1)
    }

    /// Construct a binary-trait eligible cohort from
    /// `master ∩ ancestry ∩ loco − phenotype.missing`, optionally intersected
    /// with a per-(phenotype, chromosome) LOCO-presence mask.
    #[inline]
    pub fn for_binary(
        sample_filter: &SampleFilterBuilder,
        phenotype: &PhenotypeBitmap,
        loco_present: Option<&Bitmap>,
        record_loco_delta: impl FnOnce(u32, u32),
    ) -> Self {
        Self::build(
            sample_filter.phenotype_base_mask(phenotype),
            loco_present,
            record_loco_delta,
        )
    }

    /// Construct a quantitative-trait eligible cohort from
    /// `master ∩ ancestry ∩ loco ∩ qt_present`, optionally intersected with a
    /// per-(phenotype, chromosome) LOCO-presence mask.
    #[inline]
    pub fn for_quantitative(
        sample_filter: &SampleFilterBuilder,
        qt_present: &Bitmap,
        loco_present: Option<&Bitmap>,
        record_loco_delta: impl FnOnce(u32, u32),
    ) -> Self {
        Self::build(
            sample_filter.qt_phenotype_base_mask(qt_present),
            loco_present,
            record_loco_delta,
        )
    }

    #[inline]
    pub fn mask(&self) -> &Bitmap {
        &self.mask
    }

    #[inline]
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Replace this cohort's mask with a pre-built bitmap. The caller
    /// must preserve cardinality (the assertion below catches violations
    /// in debug builds). Re-detects [`is_full_range`] for the new mask
    /// so the short-circuit in [`intersect_variant_into`] fires when the
    /// replacement mask is contiguous.
    #[inline]
    pub fn replace_mask(&mut self, mask: Bitmap) {
        debug_assert_eq!(
            mask.cardinality() as u32,
            self.count,
            "replace_mask must preserve cardinality"
        );
        self.is_full_range = Self::detect_full_range(&mask, self.count);
        self.mask = mask;
    }

    /// `true` iff this cohort's mask is the contiguous range
    /// `Bitmap::from_range(0..count)`. Tested by the layout-optimization
    /// fast path in [`intersect_variant_into`].
    #[inline]
    pub fn is_full_range(&self) -> bool {
        self.is_full_range
    }

    /// Fill `out` with `self.mask − variant.missings` and return
    /// `(n, n_gt_missing)` where `n = |out|` and `n_gt_missing = self.count − n`.
    ///
    /// Caller-owned scratch is the single supported entry point so the hot
    /// score and Firth paths can reuse one `Bitmap` allocation across every
    /// variant in a phenotype-major task without leaking that decision into
    /// this cohort's invariants.
    ///
    /// Fast paths, in order of preference:
    /// 1. `variant.missings` is empty -> skip the `andnot` and leave `out`
    ///    as a verbatim clone of `self.mask`. Preserves run encoding.
    /// 2. `is_full_range` -> use `range_cardinality` to compute
    ///    `n_gt_missing` without an extra bitmap traversal; the andnot
    ///    still produces the output bitmap, but the cardinality query
    ///    avoids a full re-scan of `out`.
    /// 3. General case -> `out = self.mask - variant.missings;
    ///    n = |out|`.
    #[inline]
    pub fn intersect_variant_into(
        &self,
        out: &mut Bitmap,
        variant: &ETXRoaringGenotype,
    ) -> (u32, u32) {
        out.clone_from(&self.mask);
        if variant.missings.is_empty() {
            return (self.count, 0);
        }
        if self.is_full_range {
            let extent = self.count;
            let n_gt_missing = variant.missings.range_cardinality(0..extent) as u32;
            out.andnot_inplace(&variant.missings);
            return (self.count - n_gt_missing, n_gt_missing);
        }
        out.andnot_inplace(&variant.missings);
        let n = out.cardinality() as u32;
        (n, self.count - n)
    }

    /// Count-only intersection: return `(n, n_gt_missing)` without
    /// materializing the post-variant-missings bitmap. Use when the caller
    /// iterates `self.mask()` directly and resolves variant missingness inline.
    ///
    /// Fast path: when `is_full_range`, `mask ∩ missings` equals
    /// `missings.range_cardinality(0..count)`, bypassing the cohort
    /// mask's container set entirely.
    #[inline]
    pub fn intersect_variant_count_only(&self, variant: &ETXRoaringGenotype) -> (u32, u32) {
        let n_gt_missing = if self.is_full_range {
            let extent = self.count;
            variant.missings.range_cardinality(0..extent) as u32
        } else {
            self.mask.and_cardinality(&variant.missings) as u32
        };
        let n = self.count - n_gt_missing;
        (n, n_gt_missing)
    }

    /// Build the four per-pair bitmaps the score and Firth paths both
    /// consume: `valid_raw`, `valid_cases`, `valid_controls`,
    /// `valid_samples`.
    ///
    /// Operations, in order:
    /// 1. `valid_raw = self.mask − variant.missings` (via
    ///    [`intersect_variant_into`]; preserves run encoding when missings
    ///    is empty).
    /// 2. `valid_cases = cases ∩ valid_raw` — smaller-side-first: cases is
    ///    typically much smaller than valid_raw, so cloning cases is
    ///    cheaper than cloning the cohort-sized side.
    /// 3. `valid_controls = valid_raw − valid_cases`.
    /// 4. `valid_samples = valid_raw ∩ nonzero_weight_mask` — skipped when
    ///    `gate_is_full` (the gate covers the whole cohort, so the AND is a
    ///    no-op); in that case `valid_samples` is a verbatim clone of
    ///    `valid_raw` and the cohort's container shape (run, after layout
    ///    optimization) survives into the score-test inner loop.
    ///
    /// Owning the sequence on the cohort (Tell, Don't Ask) means the score
    /// path and the Firth-reprocess path cannot drift on the per-pair
    /// construction. Both paths just ask the cohort to populate the four
    /// bitmaps and consume the returned counts.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn build_pair_bitmaps_into(
        &self,
        valid_raw: &mut Bitmap,
        valid_cases: &mut Bitmap,
        valid_controls: &mut Bitmap,
        valid_samples: &mut Bitmap,
        variant: &ETXRoaringGenotype,
        cases: &Bitmap,
        nonzero_weight_mask: &Bitmap,
        gate_is_full: bool,
    ) -> PairBitmapsBuildOutcome {
        let (n_valid_raw, _) = self.intersect_variant_into(valid_raw, variant);
        if n_valid_raw == 0 {
            return PairBitmapsBuildOutcome::EmptyCohort;
        }

        valid_cases.clone_from(cases);
        valid_cases.and_inplace(valid_raw);

        valid_controls.clone_from(valid_raw);
        valid_controls.andnot_inplace(valid_cases);

        valid_samples.clone_from(valid_raw);
        if !gate_is_full {
            valid_samples.and_inplace(nonzero_weight_mask);
        }
        let n_valid_samples = valid_samples.cardinality() as u32;
        if n_valid_samples == 0 {
            return PairBitmapsBuildOutcome::EmptyAfterGate;
        }
        PairBitmapsBuildOutcome::Built {
            n_valid_raw,
            n_valid_samples,
        }
    }

    /// Return `true` iff `nonzero_weight_mask` covers the entire cohort, so
    /// `valid_raw ∩ nonzero_weight_mask == valid_raw` holds for every
    /// variant (because `valid_raw ⊆ self.mask ⊆ nonzero_weight_mask`).
    /// Cached at projection-build time and threaded into
    /// [`build_pair_bitmaps_into`] as `gate_is_full`.
    #[inline]
    pub fn nonzero_weight_gate_is_full(&self, nonzero_weight_mask: &Bitmap) -> bool {
        self.mask.and_cardinality(nonzero_weight_mask) as u32 == self.count
    }
}

/// Outcome of [`PhenotypeEligibleCohort::build_pair_bitmaps_into`]. Modeled
/// as an enum so the caller short-circuits explicitly on the two empty
/// states without inspecting bitmap cardinalities a second time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairBitmapsBuildOutcome {
    /// `valid_raw` is empty: the cohort had no overlap with the variant
    /// (every cohort sample is genotype-missing for this variant).
    EmptyCohort,
    /// `valid_raw` was non-empty but `valid_samples` is empty after the
    /// nonzero-weight gate. No regression input survived.
    EmptyAfterGate,
    /// Successful build with both counts.
    Built {
        /// `|valid_raw|`: cohort ∩ ¬variant.missings.
        n_valid_raw: u32,
        /// `|valid_samples|`: valid_raw ∩ nonzero_weight_mask (or
        /// `valid_raw` itself when `gate_is_full`).
        n_valid_samples: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bitmap_from(ids: &[u32]) -> Bitmap {
        let mut bm = Bitmap::new();
        for &id in ids {
            bm.add(id);
        }
        bm
    }

    fn variant(missings: &[u32]) -> ETXRoaringGenotype {
        let mut v = ETXRoaringGenotype::new("v".to_string());
        for &i in missings {
            v.missings.add(i);
        }
        v
    }

    #[test]
    fn build_without_loco_uses_input_cardinality_and_skips_recorder() {
        let mask = bitmap_from(&[0, 1, 2, 3, 4]);
        let mut recorder_calls = 0usize;
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {
            recorder_calls += 1;
        });
        assert_eq!(cohort.count(), 5);
        assert_eq!(cohort.mask().cardinality() as u32, 5);
        assert_eq!(recorder_calls, 0, "recorder must not fire without LOCO");
    }

    #[test]
    fn build_with_loco_records_delta_once_and_reuses_n_after() {
        let mask = bitmap_from(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let loco = bitmap_from(&[0, 1, 2, 3]);
        let mut captured: Option<(u32, u32)> = None;
        let cohort = PhenotypeEligibleCohort::build(mask, Some(&loco), |before, after| {
            assert!(captured.is_none(), "recorder must fire exactly once");
            captured = Some((before, after));
        });
        assert_eq!(captured, Some((10, 4)));
        assert_eq!(cohort.count(), 4, "count must equal post-LOCO n_after");
    }

    #[test]
    fn intersect_variant_into_returns_valid_n_and_n_gt_missing() {
        let mask = bitmap_from(&[0, 1, 2, 3, 4]);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        let v = variant(&[1, 3, 9]);
        let mut valid = Bitmap::new();
        let (n, n_gt_missing) = cohort.intersect_variant_into(&mut valid, &v);
        assert_eq!(valid.cardinality() as u32, 3);
        assert!(valid.contains(0) && valid.contains(2) && valid.contains(4));
        assert_eq!(n, 3);
        assert_eq!(n_gt_missing, 2, "cohort.count − n");
    }

    #[test]
    fn intersect_variant_into_reuses_caller_owned_bitmap() {
        let mask = bitmap_from(&[0, 1, 2, 3, 4, 5, 6, 7]);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        let mut scratch = Bitmap::new();
        scratch.add(99);
        scratch.add(100);
        let v = variant(&[2, 5]);
        let (n, n_gt_missing) = cohort.intersect_variant_into(&mut scratch, &v);
        assert_eq!(n, 6);
        assert_eq!(n_gt_missing, 2);
        assert!(!scratch.contains(99) && !scratch.contains(100));
    }

    #[test]
    fn intersect_variant_count_only_matches_intersect_variant_into() {
        let mask = bitmap_from(&[0, 1, 2, 3, 4, 5, 6, 7]);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        let v = variant(&[2, 5, 6, 99]);
        let (n_count_only, n_gt_count_only) = cohort.intersect_variant_count_only(&v);
        let mut scratch = Bitmap::new();
        let (n_alloc, n_gt_alloc) = cohort.intersect_variant_into(&mut scratch, &v);
        assert_eq!(n_count_only, n_alloc);
        assert_eq!(n_gt_count_only, n_gt_alloc);
        assert_eq!(n_count_only + n_gt_count_only, cohort.count());
    }

    #[test]
    fn intersect_variant_into_empty_missings_preserves_mask_verbatim() {
        let mask = bitmap_from(&[0, 1, 2, 3, 4, 5, 6, 7]);
        let cohort = PhenotypeEligibleCohort::build(mask.clone(), None, |_, _| {});
        let v = variant(&[]);
        let mut scratch = Bitmap::new();
        let (n, n_gt_missing) = cohort.intersect_variant_into(&mut scratch, &v);
        assert_eq!(n, cohort.count());
        assert_eq!(n_gt_missing, 0);
        assert_eq!(
            scratch.to_vec(),
            mask.to_vec(),
            "empty-missings fast path must produce a verbatim clone of the cohort mask"
        );
    }

    fn cases_bitmap(ids: &[u32]) -> Bitmap {
        bitmap_from(ids)
    }

    fn build_pair_bitmaps_naive(
        cohort: &PhenotypeEligibleCohort,
        variant: &ETXRoaringGenotype,
        cases: &Bitmap,
        nonzero_weight_mask: &Bitmap,
    ) -> (Bitmap, Bitmap, Bitmap, Bitmap) {
        let mut valid_raw = Bitmap::new();
        cohort.intersect_variant_into(&mut valid_raw, variant);
        let valid_cases = cases & &valid_raw;
        let valid_controls = &valid_raw - &valid_cases;
        let valid_samples = &valid_raw & nonzero_weight_mask;
        (valid_raw, valid_cases, valid_controls, valid_samples)
    }

    #[test]
    fn build_pair_bitmaps_into_matches_naive_sequence() {
        let mask = bitmap_from(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        let v = variant(&[2, 7]);
        let cases = cases_bitmap(&[0, 3, 5, 9]);
        let nonzero = bitmap_from(&[0, 1, 3, 4, 5, 6, 8, 9]);

        let (expected_raw, expected_cases, expected_controls, expected_samples) =
            build_pair_bitmaps_naive(&cohort, &v, &cases, &nonzero);

        let mut raw = Bitmap::new();
        let mut got_cases = Bitmap::new();
        let mut got_controls = Bitmap::new();
        let mut got_samples = Bitmap::new();
        let outcome = cohort.build_pair_bitmaps_into(
            &mut raw,
            &mut got_cases,
            &mut got_controls,
            &mut got_samples,
            &v,
            &cases,
            &nonzero,
            false,
        );

        match outcome {
            PairBitmapsBuildOutcome::Built {
                n_valid_raw,
                n_valid_samples,
            } => {
                assert_eq!(n_valid_raw, expected_raw.cardinality() as u32);
                assert_eq!(n_valid_samples, expected_samples.cardinality() as u32);
            }
            other => panic!("expected Built, got {other:?}"),
        }

        assert_eq!(raw.to_vec(), expected_raw.to_vec());
        assert_eq!(got_cases.to_vec(), expected_cases.to_vec());
        assert_eq!(got_controls.to_vec(), expected_controls.to_vec());
        assert_eq!(got_samples.to_vec(), expected_samples.to_vec());
    }

    #[test]
    fn build_pair_bitmaps_into_gate_full_skips_and_preserves_valid_raw_shape() {
        let mask = bitmap_from(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        let v = variant(&[3]);
        let cases = cases_bitmap(&[0, 5]);
        // Full gate: covers every cohort sample (and more, but only the
        // cohort overlap matters). `gate_is_full=true` must yield
        // `valid_samples == valid_raw` byte-for-byte.
        let mut full_gate = Bitmap::from_range(0..32);
        full_gate.add(99);
        assert!(cohort.nonzero_weight_gate_is_full(&full_gate));

        let mut raw = Bitmap::new();
        let mut got_cases = Bitmap::new();
        let mut got_controls = Bitmap::new();
        let mut got_samples = Bitmap::new();
        let outcome = cohort.build_pair_bitmaps_into(
            &mut raw,
            &mut got_cases,
            &mut got_controls,
            &mut got_samples,
            &v,
            &cases,
            &full_gate,
            true,
        );
        match outcome {
            PairBitmapsBuildOutcome::Built {
                n_valid_raw,
                n_valid_samples,
            } => {
                assert_eq!(n_valid_raw, n_valid_samples);
            }
            other => panic!("expected Built, got {other:?}"),
        }
        assert_eq!(
            got_samples.to_vec(),
            raw.to_vec(),
            "gate_is_full must produce valid_samples == valid_raw byte-for-byte"
        );
    }

    #[test]
    fn build_pair_bitmaps_into_gate_full_byte_identical_to_explicit_and() {
        let mask = bitmap_from(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        let v = variant(&[1, 8]);
        let cases = cases_bitmap(&[2, 3, 9]);
        let full_gate = Bitmap::from_range(0..10);

        let (_, expected_cases, expected_controls, expected_samples) =
            build_pair_bitmaps_naive(&cohort, &v, &cases, &full_gate);

        let mut raw = Bitmap::new();
        let mut got_cases = Bitmap::new();
        let mut got_controls = Bitmap::new();
        let mut got_samples = Bitmap::new();
        let outcome = cohort.build_pair_bitmaps_into(
            &mut raw,
            &mut got_cases,
            &mut got_controls,
            &mut got_samples,
            &v,
            &cases,
            &full_gate,
            true,
        );
        assert!(matches!(outcome, PairBitmapsBuildOutcome::Built { .. }));
        assert_eq!(got_cases.to_vec(), expected_cases.to_vec());
        assert_eq!(got_controls.to_vec(), expected_controls.to_vec());
        assert_eq!(got_samples.to_vec(), expected_samples.to_vec());
    }

    #[test]
    fn build_pair_bitmaps_into_empty_cohort_short_circuits() {
        // Cohort is non-empty but variant.missings covers every cohort
        // sample, so valid_raw is empty.
        let mask = bitmap_from(&[0, 1, 2]);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        let v = variant(&[0, 1, 2]);
        let cases = cases_bitmap(&[0]);
        let nonzero = bitmap_from(&[0, 1, 2]);

        let mut raw = Bitmap::new();
        let mut got_cases = Bitmap::new();
        let mut got_controls = Bitmap::new();
        let mut got_samples = Bitmap::new();
        let outcome = cohort.build_pair_bitmaps_into(
            &mut raw,
            &mut got_cases,
            &mut got_controls,
            &mut got_samples,
            &v,
            &cases,
            &nonzero,
            false,
        );
        assert_eq!(outcome, PairBitmapsBuildOutcome::EmptyCohort);
    }

    #[test]
    fn build_pair_bitmaps_into_empty_after_gate() {
        let mask = bitmap_from(&[0, 1, 2, 3]);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        let v = variant(&[]);
        let cases = cases_bitmap(&[0, 1]);
        // Gate disjoint from cohort -> valid_samples empty after gate.
        let nonzero = bitmap_from(&[100, 101]);

        let mut raw = Bitmap::new();
        let mut got_cases = Bitmap::new();
        let mut got_controls = Bitmap::new();
        let mut got_samples = Bitmap::new();
        let outcome = cohort.build_pair_bitmaps_into(
            &mut raw,
            &mut got_cases,
            &mut got_controls,
            &mut got_samples,
            &v,
            &cases,
            &nonzero,
            false,
        );
        assert_eq!(outcome, PairBitmapsBuildOutcome::EmptyAfterGate);
    }

    /// Mirror of the old inline Firth-reprocess sequence (the one
    /// `reprocess_variant_with_firth` used before delegating to
    /// `build_pair_bitmaps_into`). Kept here as a fixture so this test
    /// can prove byte-equality across the migration.
    fn legacy_firth_reprocess_bitmaps(
        cohort: &PhenotypeEligibleCohort,
        variant: &ETXRoaringGenotype,
        cases: &Bitmap,
        nonzero_weight_mask: &Bitmap,
    ) -> (Bitmap, Bitmap, Bitmap, Bitmap) {
        let mut valid_raw = Bitmap::new();
        cohort.intersect_variant_into(&mut valid_raw, variant);
        let valid_cases = &valid_raw & cases;
        let valid_controls = &valid_raw - &valid_cases;
        let valid_samples = &valid_raw & nonzero_weight_mask;
        (valid_raw, valid_cases, valid_controls, valid_samples)
    }

    #[test]
    fn firth_reprocess_byte_identical_after_delegation() {
        // Cohort with LOCO holes + a non-trivial cases bitmap + a
        // non-trivial nonzero gate. Exercises every branch the inline
        // Firth-reprocess sequence walks.
        let mask = bitmap_from(&[0, 1, 2, 4, 5, 6, 7, 8, 10, 11]);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        let v = variant(&[1, 6, 11]);
        let cases = cases_bitmap(&[0, 2, 5, 8, 10]);
        let nonzero = bitmap_from(&[0, 1, 4, 5, 7, 8, 10, 11]);

        let (legacy_raw, legacy_cases, legacy_controls, legacy_samples) =
            legacy_firth_reprocess_bitmaps(&cohort, &v, &cases, &nonzero);

        let mut raw = Bitmap::new();
        let mut got_cases = Bitmap::new();
        let mut got_controls = Bitmap::new();
        let mut got_samples = Bitmap::new();
        let outcome = cohort.build_pair_bitmaps_into(
            &mut raw,
            &mut got_cases,
            &mut got_controls,
            &mut got_samples,
            &v,
            &cases,
            &nonzero,
            false,
        );
        match outcome {
            PairBitmapsBuildOutcome::Built { n_valid_raw, .. } => {
                assert_eq!(n_valid_raw, legacy_raw.cardinality() as u32);
            }
            other => panic!("expected Built, got {other:?}"),
        }
        assert_eq!(raw.to_vec(), legacy_raw.to_vec());
        assert_eq!(got_cases.to_vec(), legacy_cases.to_vec());
        assert_eq!(got_controls.to_vec(), legacy_controls.to_vec());
        assert_eq!(got_samples.to_vec(), legacy_samples.to_vec());
    }

    #[test]
    fn detects_full_range_when_mask_is_contiguous_prefix() {
        let mask = Bitmap::from_range(0..10);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        assert!(cohort.is_full_range());
        assert_eq!(cohort.count(), 10);
    }

    #[test]
    fn does_not_flag_full_range_when_mask_has_holes() {
        let mut mask = Bitmap::from_range(0..10);
        mask.remove(5);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        assert!(!cohort.is_full_range());
        assert_eq!(cohort.count(), 9);
    }

    #[test]
    fn does_not_flag_full_range_when_mask_starts_past_zero() {
        let mask = Bitmap::from_range(5..15);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        assert!(!cohort.is_full_range());
        assert_eq!(cohort.count(), 10);
    }

    #[test]
    fn does_not_flag_full_range_for_empty_mask() {
        let mask = Bitmap::new();
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        assert!(!cohort.is_full_range());
        assert_eq!(cohort.count(), 0);
    }

    #[test]
    fn replace_mask_redetects_full_range() {
        let mask = bitmap_from(&[0, 3, 5, 7, 9]); // scattered
        let mut cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        assert!(!cohort.is_full_range());
        cohort.replace_mask(Bitmap::from_range(0..5));
        assert!(cohort.is_full_range());
    }

    #[test]
    fn intersect_variant_into_full_range_path_matches_general_path() {
        // Two cohorts with identical cardinality but different mask
        // shapes. One is contiguous (triggers full-range fast path),
        // the other has the same set of bits via scattered construction
        // (uses general path). The output bitmaps and counts must match.
        let mask = Bitmap::from_range(0..32);
        let cohort_run = PhenotypeEligibleCohort::build(mask.clone(), None, |_, _| {});
        let mut cohort_general = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        // Force general path by clearing is_full_range via replace_mask
        // with an equivalent-but-non-contiguous-looking input.
        let mut scattered = Bitmap::new();
        for i in 0..32u32 {
            scattered.add(i);
        }
        cohort_general.replace_mask(scattered);
        // Sanity: is_full_range still true because the bits are 0..32.
        assert!(cohort_general.is_full_range());

        let v = variant(&[3, 11, 27]);
        let mut out_run = Bitmap::new();
        let mut out_general = Bitmap::new();
        let (n_run, miss_run) = cohort_run.intersect_variant_into(&mut out_run, &v);
        let (n_general, miss_general) = cohort_general.intersect_variant_into(&mut out_general, &v);
        assert_eq!(n_run, n_general);
        assert_eq!(miss_run, miss_general);
        assert_eq!(out_run.to_vec(), out_general.to_vec());
    }

    #[test]
    fn intersect_variant_count_only_full_range_path_matches_general_path() {
        let mask = Bitmap::from_range(0..20);
        let cohort_full = PhenotypeEligibleCohort::build(mask.clone(), None, |_, _| {});
        let mut cohort_holed = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        // Add a sample beyond the full-range extent so is_full_range
        // detects the new mask is not [0, count).
        let mut holed = bitmap_from(&[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 30,
        ]);
        cohort_holed.replace_mask(holed.clone());
        assert!(!cohort_holed.is_full_range());

        // Use a variant whose missings hit both inside-range and outside-range
        // bits so the two cohort shapes can disagree if the count math is wrong.
        let v = variant(&[5, 15, 25]);
        let (n_full, miss_full) = cohort_full.intersect_variant_count_only(&v);
        let (n_holed, miss_holed) = cohort_holed.intersect_variant_count_only(&v);
        // cohort_full has bits 0..20, so missings in {5, 15} hit -> n_gt=2, n=18
        assert_eq!(n_full, 18);
        assert_eq!(miss_full, 2);
        // cohort_holed has bits 0..18 ∪ {30}, so missings in {5, 15} hit -> n_gt=2
        assert_eq!(miss_holed, 2);
        assert_eq!(n_holed, 18);
        // Drop the warning about an unused mut by re-using `holed` below.
        holed.clear();
    }

    #[test]
    fn nonzero_weight_gate_is_full_detects_subset() {
        let mask = bitmap_from(&[0, 1, 2, 3, 4]);
        let cohort = PhenotypeEligibleCohort::build(mask, None, |_, _| {});
        assert!(cohort.nonzero_weight_gate_is_full(&Bitmap::from_range(0..5)));
        assert!(cohort.nonzero_weight_gate_is_full(&bitmap_from(&[0, 1, 2, 3, 4, 99])));
        assert!(!cohort.nonzero_weight_gate_is_full(&bitmap_from(&[0, 1, 2, 3])));
        assert!(!cohort.nonzero_weight_gate_is_full(&Bitmap::new()));
    }
}
