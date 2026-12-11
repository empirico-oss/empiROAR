use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use croaring::Bitmap;
use ndarray::{Array1, Array2};

use crate::eligible_cohort::{PairBitmapsBuildOutcome, PhenotypeEligibleCohort};
use crate::entities::{compute_binary_allele_counts, BinaryContingencyTable, RegressionType};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{
    mean_alt_coded_dosage_from_counts, HarmonizationCoding, VariantCodingMismatch,
};
#[cfg(test)]
use empiroar_core::genotype_orientation::{resolve_alt_dosage_parquet_alt, ParquetAltCoded};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EffectiveMacFilterDecision {
    Pass,
    BelowMin,
    AboveMax,
}

/// Evaluate inclusive effective-MAC bounds for a single emitted row.
#[inline]
pub(super) fn evaluate_row_effective_mac_filter(
    effective_mac: u32,
    min_effective_mac_filter: Option<u32>,
    max_effective_mac_filter: Option<u32>,
) -> EffectiveMacFilterDecision {
    if let Some(min_mac) = min_effective_mac_filter {
        if effective_mac < min_mac {
            return EffectiveMacFilterDecision::BelowMin;
        }
    }
    if let Some(max_mac) = max_effective_mac_filter {
        if effective_mac > max_mac {
            return EffectiveMacFilterDecision::AboveMax;
        }
    }
    EffectiveMacFilterDecision::Pass
}

#[inline]
pub(super) fn gate_row_effective_mac(
    effective_mac: u32,
    min_effective_mac_filter: Option<u32>,
    max_effective_mac_filter: Option<u32>,
    stats: &mut super::RowEffectiveMacFilterStats,
) -> bool {
    let decision = evaluate_row_effective_mac_filter(
        effective_mac,
        min_effective_mac_filter,
        max_effective_mac_filter,
    );
    stats.record(decision);
    decision == EffectiveMacFilterDecision::Pass
}

/// Mean ALT-coded dosage on `valid_samples` (0/1/2 counts, missing excluded from denominator).
#[cfg(test)]
#[inline]
pub(super) fn mean_genotype_on_valid_samples(
    variant: &ETXRoaringGenotype,
    valid_samples: &Bitmap,
) -> f64 {
    mean_genotype_on_valid_samples_oriented(variant.as_oriented(), valid_samples)
}

/// Orientation-aware mean ALT-coded dosage on `valid_samples`.
#[cfg(test)]
#[inline]
pub(super) fn mean_genotype_on_valid_samples_oriented(
    oriented: empiroar_core::genotype_orientation::OrientedGenotype<'_>,
    valid_samples: &Bitmap,
) -> f64 {
    empiroar_core::genotype_orientation::mean_alt_coded_dosage_oriented(oriented, valid_samples)
}

/// Hom-ref samples in `[0, master_n_samples)` under ALT coding: complement of
/// het, alt-hom, and missing carrier bitmaps within the master universe.
///
/// Production sparse Firth complements inside the projection bitmap, not the
/// master range. This full-universe helper remains for the recode twin the
/// unit tests compare against.
#[cfg(test)]
#[inline]
pub(super) fn hom_ref_bitmap_complement_into(
    out: &mut Bitmap,
    hets: &Bitmap,
    encoded_homs: &Bitmap,
    missings: &Bitmap,
    master_n_samples: u32,
) {
    empiroar_core::genotype_orientation::hom_ref_bitmap_complement_into(
        out,
        hets,
        encoded_homs,
        missings,
        master_n_samples,
    );
}
#[cfg(test)]
pub(super) fn hom_ref_bitmap_complement(
    hets: &Bitmap,
    encoded_homs: &Bitmap,
    missings: &Bitmap,
    master_n_samples: u32,
) -> Bitmap {
    let mut out = Bitmap::new();
    hom_ref_bitmap_complement_into(&mut out, hets, encoded_homs, missings, master_n_samples);
    out
}

/// Rebuild roaring bitmaps for minor-allele genotype coding (`2 - g` on 0/1/2 ALT coding).
///
/// `master_n_samples` must be the master sample universe size; bitmap indices
/// span `0..master_n_samples`. Writes into `out`, reusing bitmap capacity.
///
/// A full decode uses this. A scoped decode uses
/// [`recode_variant_to_minor_allele_genotype_within`]: complementing the
/// master range paints every index the decoder left absent as hom-alt.
///
/// GWAS does not recode a cohort to the minor allele. Tests still build
/// the minor-coded twin to check that sparse Firth restores the ALT beta.
#[cfg(test)]
#[inline]
pub(super) fn recode_variant_to_minor_allele_genotype_into(
    variant: &ETXRoaringGenotype,
    master_n_samples: u32,
    out: &mut ETXRoaringGenotype,
) {
    out.variant_id.clear();
    out.variant_id.push_str(&variant.variant_id);
    out.missings.clone_from(&variant.missings);
    out.hets.clone_from(&variant.hets);
    hom_ref_bitmap_complement_into(
        &mut out.encoded_homs,
        &variant.hets,
        &variant.encoded_homs,
        &variant.missings,
        master_n_samples,
    );
    out.set_encoded_allele_is_alt(true);
}

/// [`recode_variant_to_minor_allele_genotype_into`] against a decoded universe.
///
/// The scored hom slot is `universe` minus the three stored bitmaps. Indices
/// outside `universe` stay unset. Test-only: production does not recode.
#[cfg(test)]
#[inline]
pub(super) fn recode_variant_to_minor_allele_genotype_within(
    variant: &ETXRoaringGenotype,
    universe: &Bitmap,
    out: &mut ETXRoaringGenotype,
) {
    out.variant_id.clear();
    out.variant_id.push_str(&variant.variant_id);
    out.missings.clone_from(&variant.missings);
    out.hets.clone_from(&variant.hets);
    empiroar_core::genotype_orientation::hom_ref_bitmap_complement_within_into(
        &mut out.encoded_homs,
        &variant.hets,
        &variant.encoded_homs,
        &variant.missings,
        universe,
    );
    out.set_encoded_allele_is_alt(true);
}

/// Allocating wrapper for unit tests.
#[cfg(test)]
pub(super) fn recode_variant_to_minor_allele_genotype(
    variant: &ETXRoaringGenotype,
    master_n_samples: u32,
) -> ETXRoaringGenotype {
    let mut out = ETXRoaringGenotype::new(String::new());
    recode_variant_to_minor_allele_genotype_into(variant, master_n_samples, &mut out);
    out
}

#[inline(always)]
pub(super) fn compute_mean_genotype_from_counts(
    n_alt_hom: f64,
    n_het: f64,
    n_missing: f64,
    n_total: f64,
) -> f64 {
    mean_alt_coded_dosage_from_counts(n_alt_hom, n_het, n_missing, n_total)
}

#[inline(always)]
pub(super) fn is_monomorphic_regression_counts(
    n_alt_hom: u64,
    n_het: u64,
    n_missing: u64,
    n_total: u64,
) -> bool {
    let n_non_missing = n_total.saturating_sub(n_missing);
    if n_non_missing == 0 {
        return true;
    }
    if n_alt_hom + n_het > n_non_missing {
        return false;
    }
    let n_hom_ref = n_non_missing - n_alt_hom - n_het;
    let non_zero_classes = (n_hom_ref > 0) as u8 + (n_het > 0) as u8 + (n_alt_hom > 0) as u8;
    non_zero_classes <= 1
}

/// Resolve a sample's genotype dosage, mean-imputing missing calls to the per-SNP
/// average. Always returns a value.
#[inline(always)]
pub(super) fn resolve_genotype_from_bitmaps(
    alt_hom: &Bitmap,
    het: &Bitmap,
    missing: &Bitmap,
    sample_idx_u32: u32,
    mean_genotype: f64,
) -> f64 {
    empiroar_core::genotype_orientation::resolve_alt_dosage_from_bitmaps(
        alt_hom,
        het,
        missing,
        sample_idx_u32,
        mean_genotype,
        true,
    )
}

#[cfg(test)]
#[inline(always)]
pub(super) fn resolve_genotype_from_variant(
    variant: &ETXRoaringGenotype,
    sample_idx_u32: u32,
    mean_genotype: f64,
) -> f64 {
    resolve_genotype_from_variant_oriented(variant.as_oriented(), sample_idx_u32, mean_genotype)
}

#[cfg(test)]
#[inline(always)]
pub(super) fn resolve_genotype_from_parquet_alt(
    parquet_alt: ParquetAltCoded<'_>,
    sample_idx_u32: u32,
    mean_genotype: f64,
) -> f64 {
    resolve_alt_dosage_parquet_alt(parquet_alt, sample_idx_u32, mean_genotype)
}

#[cfg(test)]
#[inline(always)]
pub(super) fn resolve_genotype_from_variant_oriented(
    oriented: empiroar_core::genotype_orientation::OrientedGenotype<'_>,
    sample_idx_u32: u32,
    mean_genotype: f64,
) -> f64 {
    empiroar_core::genotype_orientation::resolve_alt_dosage(oriented, sample_idx_u32, mean_genotype)
}

#[inline]
pub(super) fn has_finite_covariates(covariate_matrix: &Array2<f64>, sample_idx: usize) -> bool {
    covariate_matrix
        .row(sample_idx)
        .iter()
        .all(|value| value.is_finite())
}

pub(super) fn filter_indices_with_finite_covariates(
    covariate_matrix: &Array2<f64>,
    candidate_indices: &[usize],
) -> Vec<usize> {
    candidate_indices
        .iter()
        .copied()
        .filter(|&sample_idx| has_finite_covariates(covariate_matrix, sample_idx))
        .collect()
}

pub(super) fn collect_quantitative_valid_samples(
    ancestry_sample_indices: &[usize],
    values: &Array1<f64>,
    missing_mask: &[bool],
    covariate_matrix: &Array2<f64>,
) -> (Vec<usize>, Vec<f64>, Bitmap) {
    let mut valid_indices = Vec::new();
    let mut valid_values = Vec::new();
    let mut qt_present = Bitmap::new();

    for &sample_idx in ancestry_sample_indices {
        if sample_idx >= values.len() || sample_idx >= missing_mask.len() {
            continue;
        }
        if missing_mask[sample_idx] || !values[sample_idx].is_finite() {
            continue;
        }
        if !has_finite_covariates(covariate_matrix, sample_idx) {
            continue;
        }

        valid_indices.push(sample_idx);
        valid_values.push(values[sample_idx]);
        qt_present.add(sample_idx as u32);
    }

    (valid_indices, valid_values, qt_present)
}

/// Reusable roaring bitmaps for per-pair contingency table construction.
/// Populated via [`build_harmonized_binary_table`] and rebound across
/// variants in a phenotype-major chunk.
pub(super) struct PairBitmapScratch {
    pub valid_raw: Bitmap,
    pub valid_cases: Bitmap,
    pub valid_controls: Bitmap,
    pub valid_samples: Bitmap,
    orientation_scratch: ETXRoaringGenotype,
}

impl Default for PairBitmapScratch {
    fn default() -> Self {
        Self {
            valid_raw: Bitmap::new(),
            valid_cases: Bitmap::new(),
            valid_controls: Bitmap::new(),
            valid_samples: Bitmap::new(),
            orientation_scratch: ETXRoaringGenotype::new(String::new()),
        }
    }
}

/// Which genotype bitmaps the carrier loop should read after harmonization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HarmonizedGenotypeSlot {
    /// `alt_coded_variant_for_analysis` borrowed the source variant.
    Source,
    /// Canonicalized or Tier-A flip decode in `orientation_scratch`.
    OrientationScratch,
}

/// Harmonized table build for one `(variant, phenotype, cohort)` pair.
pub(super) struct HarmonizedPairTableBuild {
    pub table: BinaryContingencyTable,
    pub n_valid_raw: u32,
    pub n_valid_samples: u32,
    pub flipped: bool,
    pub genotype_slot: HarmonizedGenotypeSlot,
}

impl HarmonizedPairTableBuild {
    #[inline]
    pub(super) fn scored_genotype<'a>(
        &self,
        variant: &'a ETXRoaringGenotype,
        scratch: &'a PairBitmapScratch,
    ) -> &'a ETXRoaringGenotype {
        harmonized_scored_genotype(self.genotype_slot, variant, scratch)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn scored_parquet_alt<'a>(
        &self,
        variant: &'a ETXRoaringGenotype,
        scratch: &'a PairBitmapScratch,
    ) -> ParquetAltCoded<'a> {
        harmonized_scored_parquet_alt(self.genotype_slot, variant, scratch)
    }
}

#[inline]
fn harmonized_scored_genotype<'a>(
    genotype_slot: HarmonizedGenotypeSlot,
    variant: &'a ETXRoaringGenotype,
    scratch: &'a PairBitmapScratch,
) -> &'a ETXRoaringGenotype {
    match genotype_slot {
        HarmonizedGenotypeSlot::OrientationScratch => &scratch.orientation_scratch,
        HarmonizedGenotypeSlot::Source => variant,
    }
}

/// Parquet-ALT view of a harmonized genotype for per-sample dosage reads.
#[cfg(test)]
#[inline]
fn harmonized_scored_parquet_alt<'a>(
    genotype_slot: HarmonizedGenotypeSlot,
    variant: &'a ETXRoaringGenotype,
    scratch: &'a PairBitmapScratch,
) -> ParquetAltCoded<'a> {
    ParquetAltCoded::from_harmonized_genotype(harmonized_scored_genotype(
        genotype_slot,
        variant,
        scratch,
    ))
}

/// Where a complement may paint bits.
///
/// `Master` is a full decode. `Decoded` is the sample-set union whose
/// containers the block decoder materialized. A later ancestry mask is a
/// subset of that union, so the two agree on every index the kernel reads.
#[derive(Clone, Copy)]
pub(crate) enum ComplementScope<'a> {
    Master { master_n_samples: u32 },
    Decoded { samples: &'a Bitmap },
}

/// Decode storage tiers to stored ALT and select which scratch slot holds
/// that genotype. Score, SPA, dense Firth, and QT read it. Sparse Firth
/// wraps the same borrow and walks the rare allele itself; the dispatcher
/// restores stored ALT once. This decode does not complement again.
struct HarmonizedGenotypeOutcome {
    genotype_slot: HarmonizedGenotypeSlot,
}

fn harmonize_genotype_within(
    variant: &ETXRoaringGenotype,
    coding: HarmonizationCoding,
    scope: ComplementScope<'_>,
    orientation_scratch: &mut ETXRoaringGenotype,
) -> Result<HarmonizedGenotypeOutcome, VariantCodingMismatch> {
    let alt_coded =
        match scope {
            ComplementScope::Master { master_n_samples } => coding
                .dataset()
                .alt_coded_for_analysis(variant, master_n_samples, orientation_scratch)?,
            ComplementScope::Decoded { samples } => coding
                .dataset()
                .alt_coded_for_analysis_within(variant, samples, orientation_scratch)?,
        };
    let alt_coded_slot = if std::ptr::eq(alt_coded.genotype(), variant) {
        HarmonizedGenotypeSlot::Source
    } else {
        HarmonizedGenotypeSlot::OrientationScratch
    };
    Ok(HarmonizedGenotypeOutcome {
        genotype_slot: alt_coded_slot,
    })
}

/// Stored-ALT view of `variant` for QT scoring, decoded into `scratch`
/// when the dataset coding requires it. Hom-alt, het and missing are
/// regression-aligned dosage classes. The decode does not complement again,
/// and its missing set is the source's.
pub(super) fn harmonized_genotype_within<'a>(
    variant: &'a ETXRoaringGenotype,
    coding: HarmonizationCoding,
    scope: ComplementScope<'_>,
    scratch: &'a mut PairBitmapScratch,
) -> Result<&'a ETXRoaringGenotype, VariantCodingMismatch> {
    let harmonized =
        harmonize_genotype_within(variant, coding, scope, &mut scratch.orientation_scratch)?;
    Ok(harmonized_scored_genotype(
        harmonized.genotype_slot,
        variant,
        scratch,
    ))
}

/// Single source of truth for binary contingency tables on the score and
/// Fisher paths. Builds cohort ∩ variant-valid bitmaps and decodes storage
/// tiers to stored ALT. Emitted cells and `n` are the `n_valid_raw` table
/// (phenotype-eligible samples minus genotype-missing calls). `valid_samples`
/// (`valid_raw ∩ nonzero_weight_mask`) is the regression set, not the table.
///
/// The score path calls this from another module. A non-test lib build of
/// this file alone does not see that caller, so the allow stays.
#[inline]
#[allow(dead_code)]
pub(super) fn build_harmonized_binary_table(
    variant: &ETXRoaringGenotype,
    cohort: &PhenotypeEligibleCohort,
    cases: &Bitmap,
    nonzero_weight_mask: &Bitmap,
    gate_is_full: bool,
    coding: HarmonizationCoding,
    regression_type: &RegressionType,
    scratch: &mut PairBitmapScratch,
) -> Result<Option<HarmonizedPairTableBuild>, VariantCodingMismatch> {
    build_harmonized_binary_table_within(
        variant,
        cohort,
        cases,
        nonzero_weight_mask,
        gate_is_full,
        coding,
        ComplementScope::Master {
            master_n_samples: coding.master_n_samples(),
        },
        regression_type,
        scratch,
    )
}

pub(super) fn build_harmonized_binary_table_within(
    variant: &ETXRoaringGenotype,
    cohort: &PhenotypeEligibleCohort,
    cases: &Bitmap,
    nonzero_weight_mask: &Bitmap,
    gate_is_full: bool,
    coding: HarmonizationCoding,
    scope: ComplementScope<'_>,
    regression_type: &RegressionType,
    scratch: &mut PairBitmapScratch,
) -> Result<Option<HarmonizedPairTableBuild>, VariantCodingMismatch> {
    let outcome = cohort.build_pair_bitmaps_into(
        &mut scratch.valid_raw,
        &mut scratch.valid_cases,
        &mut scratch.valid_controls,
        &mut scratch.valid_samples,
        variant,
        cases,
        nonzero_weight_mask,
        gate_is_full,
    );
    let (n_valid_raw, n_valid_samples) = match outcome {
        PairBitmapsBuildOutcome::Built {
            n_valid_raw,
            n_valid_samples,
        } => (n_valid_raw, n_valid_samples),
        PairBitmapsBuildOutcome::EmptyCohort | PairBitmapsBuildOutcome::EmptyAfterGate => {
            return Ok(None);
        }
    };
    let harmonized =
        harmonize_genotype_within(variant, coding, scope, &mut scratch.orientation_scratch)?;
    let alt_coded = harmonized_scored_genotype(harmonized.genotype_slot, variant, scratch);
    let counts = compute_binary_allele_counts(
        &scratch.valid_cases,
        &scratch.valid_controls,
        &alt_coded.encoded_homs,
        &alt_coded.hets,
    );
    let table = BinaryContingencyTable::for_row(&counts, n_valid_raw, cohort, regression_type);
    Ok(Some(HarmonizedPairTableBuild {
        table,
        n_valid_raw,
        n_valid_samples,
        flipped: false,
        genotype_slot: harmonized.genotype_slot,
    }))
}

#[derive(Debug, Default)]
pub(super) struct SampleSetTestTimingAccumulator {
    score_total_ns: AtomicU64,
    score_count: AtomicU64,
    score_preprocessing_sample_filter_ns: AtomicU64,
    score_preprocessing_allele_count_ns: AtomicU64,
    score_null_fit_lookup_or_prepare_ns: AtomicU64,
    score_residualization_ns: AtomicU64,
    score_residualization_bitmap_intersections_ns: AtomicU64,
    score_residualization_master_index_mapping_ns: AtomicU64,
    score_residualization_accumulation_ns: AtomicU64,
    score_residualization_accumulation_het_loop_ns: AtomicU64,
    score_residualization_accumulation_hom_loop_ns: AtomicU64,
    score_residualization_accumulation_missing_loop_ns: AtomicU64,
    score_residualization_accumulation_intercept_pass1_ns: AtomicU64,
    score_residualization_accumulation_intercept_pass2_ns: AtomicU64,
    score_residualization_linear_algebra_ns: AtomicU64,
    score_compute_ns: AtomicU64,
    firth_total_ns: AtomicU64,
    firth_count: AtomicU64,
    firth_null_fit_lookup_or_prepare_ns: AtomicU64,
    #[cfg(feature = "otel")]
    firth_carrier_projection_or_residualization_ns: AtomicU64,
    #[cfg(feature = "otel")]
    firth_fit_ns: AtomicU64,
    fisher_total_ns: AtomicU64,
    fisher_count: AtomicU64,
    fisher_contingency_and_pvalue_ns: AtomicU64,
    /// Chunk-level elapsed time per phenotype. One entry per phenotype the
    /// sample set scored; chunks of the same phenotype saturating-add to the
    /// same atomic. The mutex covers lookup and insert only. The phenotype-major
    /// score path resolves each slot before `par_iter` and adds without taking
    /// this lock. Each task adds its `Instant` elapsed time, so the sum is
    /// per-task worker time, neither CPU time nor wall time: a phenotype that
    /// occupies the whole pool reports about `num_threads` times its wall
    /// time. Only binary phenotype-major scoring tasks record here.
    phenotype_chunk_ns: Mutex<std::collections::HashMap<String, Arc<AtomicU64>>>,
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "otel"), allow(dead_code))]
pub(super) struct SampleSetTestTimingSnapshot {
    pub(super) score_total_ns: u64,
    pub(super) score_count: u64,
    pub(super) score_preprocessing_sample_filter_ns: u64,
    pub(super) score_preprocessing_allele_count_ns: u64,
    pub(super) score_null_fit_lookup_or_prepare_ns: u64,
    pub(super) score_residualization_ns: u64,
    pub(super) score_residualization_bitmap_intersections_ns: u64,
    pub(super) score_residualization_master_index_mapping_ns: u64,
    pub(super) score_residualization_accumulation_ns: u64,
    pub(super) score_residualization_accumulation_het_loop_ns: u64,
    pub(super) score_residualization_accumulation_hom_loop_ns: u64,
    pub(super) score_residualization_accumulation_missing_loop_ns: u64,
    pub(super) score_residualization_accumulation_intercept_pass1_ns: u64,
    pub(super) score_residualization_accumulation_intercept_pass2_ns: u64,
    pub(super) score_residualization_linear_algebra_ns: u64,
    pub(super) score_compute_ns: u64,
    pub(super) firth_total_ns: u64,
    pub(super) firth_count: u64,
    pub(super) firth_null_fit_lookup_or_prepare_ns: u64,
    #[cfg(feature = "otel")]
    pub(super) firth_carrier_projection_or_residualization_ns: u64,
    #[cfg(feature = "otel")]
    pub(super) firth_fit_ns: u64,
    pub(super) fisher_total_ns: u64,
    pub(super) fisher_count: u64,
    pub(super) fisher_contingency_and_pvalue_ns: u64,
}

impl SampleSetTestTimingAccumulator {
    #[inline]
    fn add_duration_ns(target: &AtomicU64, duration: std::time::Duration) {
        target.fetch_add(
            duration.as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
    }

    #[inline]
    pub(super) fn add_score(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.score_total_ns, duration);
        self.score_count.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn add_firth(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.firth_total_ns, duration);
        self.firth_count.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn add_fisher(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.fisher_total_ns, duration);
        self.fisher_count.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn add_score_null_fit_lookup_or_prepare(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.score_null_fit_lookup_or_prepare_ns, duration);
    }

    #[inline]
    pub(super) fn add_score_preprocessing_sample_filter(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.score_preprocessing_sample_filter_ns, duration);
    }

    #[inline]
    pub(super) fn add_score_preprocessing_allele_count(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.score_preprocessing_allele_count_ns, duration);
    }

    #[inline]
    pub(super) fn add_score_residualization(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.score_residualization_ns, duration);
    }

    #[inline]
    pub(super) fn add_score_residualization_bitmap_intersections(
        &self,
        duration: std::time::Duration,
    ) {
        Self::add_duration_ns(
            &self.score_residualization_bitmap_intersections_ns,
            duration,
        );
    }

    #[inline]
    pub(super) fn add_score_residualization_master_index_mapping(
        &self,
        duration: std::time::Duration,
    ) {
        Self::add_duration_ns(
            &self.score_residualization_master_index_mapping_ns,
            duration,
        );
    }

    #[inline]
    pub(super) fn add_score_residualization_accumulation(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.score_residualization_accumulation_ns, duration);
    }

    #[inline]
    pub(super) fn add_score_residualization_accumulation_het_loop(
        &self,
        duration: std::time::Duration,
    ) {
        Self::add_duration_ns(
            &self.score_residualization_accumulation_het_loop_ns,
            duration,
        );
    }

    #[inline]
    pub(super) fn add_score_residualization_accumulation_hom_loop(
        &self,
        duration: std::time::Duration,
    ) {
        Self::add_duration_ns(
            &self.score_residualization_accumulation_hom_loop_ns,
            duration,
        );
    }

    #[inline]
    pub(super) fn add_score_residualization_accumulation_missing_loop(
        &self,
        duration: std::time::Duration,
    ) {
        Self::add_duration_ns(
            &self.score_residualization_accumulation_missing_loop_ns,
            duration,
        );
    }

    #[inline]
    pub(super) fn add_score_residualization_accumulation_intercept_pass1(
        &self,
        duration: std::time::Duration,
    ) {
        Self::add_duration_ns(
            &self.score_residualization_accumulation_intercept_pass1_ns,
            duration,
        );
    }

    #[inline]
    pub(super) fn add_score_residualization_accumulation_intercept_pass2(
        &self,
        duration: std::time::Duration,
    ) {
        Self::add_duration_ns(
            &self.score_residualization_accumulation_intercept_pass2_ns,
            duration,
        );
    }

    #[inline]
    pub(super) fn add_score_residualization_linear_algebra(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.score_residualization_linear_algebra_ns, duration);
    }

    #[inline]
    pub(super) fn add_score_compute(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.score_compute_ns, duration);
    }

    #[inline]
    pub(super) fn add_firth_null_fit_lookup_or_prepare(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.firth_null_fit_lookup_or_prepare_ns, duration);
    }

    #[cfg(feature = "otel")]
    #[inline]
    pub(super) fn add_firth_carrier_projection_or_residualization(
        &self,
        duration: std::time::Duration,
    ) {
        Self::add_duration_ns(
            &self.firth_carrier_projection_or_residualization_ns,
            duration,
        );
    }

    #[cfg(feature = "otel")]
    #[inline]
    pub(super) fn add_firth_fit(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.firth_fit_ns, duration);
    }

    #[inline]
    pub(super) fn add_fisher_contingency_and_pvalue(&self, duration: std::time::Duration) {
        Self::add_duration_ns(&self.fisher_contingency_and_pvalue_ns, duration);
    }

    /// Resolve one atomic slot per phenotype. Allocates the id `String` once.
    /// The phenotype-major score path calls this before `par_iter` so each
    /// task adds without taking the map mutex.
    pub(super) fn phenotype_chunk_slot(&self, phenotype_id: &str) -> Arc<AtomicU64> {
        let mut map = self
            .phenotype_chunk_ns
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        map.entry(phenotype_id.to_string())
            .or_insert_with(|| Arc::new(AtomicU64::new(0)))
            .clone()
    }

    /// Saturating-add into a slot resolved by [`Self::phenotype_chunk_slot`].
    /// Does not lock the phenotype map.
    #[inline]
    pub(super) fn add_phenotype_chunk_to_slot(slot: &AtomicU64, duration: std::time::Duration) {
        let ns = duration.as_nanos().min(u64::MAX as u128) as u64;
        let mut cur = slot.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_add(ns);
            match slot.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
    }

    /// Add one phenotype-major chunk's elapsed time. Looks up or inserts the
    /// slot under the map mutex, then saturating-adds outside it. The score
    /// path uses [`Self::phenotype_chunk_slot`] instead so parallel tasks do
    /// not take that lock. Tests are the only callers.
    #[cfg(test)]
    pub(super) fn add_phenotype_chunk(&self, phenotype_id: &str, duration: std::time::Duration) {
        let slot = self.phenotype_chunk_slot(phenotype_id);
        Self::add_phenotype_chunk_to_slot(&slot, duration);
    }

    /// Phenotype id to summed chunk nanoseconds, for the sidecar. Empty when
    /// the sample set scored no phenotype chunks.
    pub(super) fn phenotype_chunk_ns(&self) -> std::collections::HashMap<String, u64> {
        self.phenotype_chunk_ns
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .map(|(phenotype_id, ns)| (phenotype_id.clone(), ns.load(Ordering::Relaxed)))
            .collect()
    }

    /// Drop phenotype-chunk counters only. The accumulator entry and every
    /// other timing counter stay, so a later chunk of this sample set still
    /// has a place to record.
    pub(super) fn clear_phenotype_chunk_ns(&self) {
        self.phenotype_chunk_ns
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }

    #[inline]
    pub(super) fn snapshot(&self) -> SampleSetTestTimingSnapshot {
        SampleSetTestTimingSnapshot {
            score_total_ns: self.score_total_ns.load(Ordering::Relaxed),
            score_count: self.score_count.load(Ordering::Relaxed),
            score_preprocessing_sample_filter_ns: self
                .score_preprocessing_sample_filter_ns
                .load(Ordering::Relaxed),
            score_preprocessing_allele_count_ns: self
                .score_preprocessing_allele_count_ns
                .load(Ordering::Relaxed),
            score_null_fit_lookup_or_prepare_ns: self
                .score_null_fit_lookup_or_prepare_ns
                .load(Ordering::Relaxed),
            score_residualization_ns: self.score_residualization_ns.load(Ordering::Relaxed),
            score_residualization_bitmap_intersections_ns: self
                .score_residualization_bitmap_intersections_ns
                .load(Ordering::Relaxed),
            score_residualization_master_index_mapping_ns: self
                .score_residualization_master_index_mapping_ns
                .load(Ordering::Relaxed),
            score_residualization_accumulation_ns: self
                .score_residualization_accumulation_ns
                .load(Ordering::Relaxed),
            score_residualization_accumulation_het_loop_ns: self
                .score_residualization_accumulation_het_loop_ns
                .load(Ordering::Relaxed),
            score_residualization_accumulation_hom_loop_ns: self
                .score_residualization_accumulation_hom_loop_ns
                .load(Ordering::Relaxed),
            score_residualization_accumulation_missing_loop_ns: self
                .score_residualization_accumulation_missing_loop_ns
                .load(Ordering::Relaxed),
            score_residualization_accumulation_intercept_pass1_ns: self
                .score_residualization_accumulation_intercept_pass1_ns
                .load(Ordering::Relaxed),
            score_residualization_accumulation_intercept_pass2_ns: self
                .score_residualization_accumulation_intercept_pass2_ns
                .load(Ordering::Relaxed),
            score_residualization_linear_algebra_ns: self
                .score_residualization_linear_algebra_ns
                .load(Ordering::Relaxed),
            score_compute_ns: self.score_compute_ns.load(Ordering::Relaxed),
            firth_total_ns: self.firth_total_ns.load(Ordering::Relaxed),
            firth_count: self.firth_count.load(Ordering::Relaxed),
            firth_null_fit_lookup_or_prepare_ns: self
                .firth_null_fit_lookup_or_prepare_ns
                .load(Ordering::Relaxed),
            #[cfg(feature = "otel")]
            firth_carrier_projection_or_residualization_ns: self
                .firth_carrier_projection_or_residualization_ns
                .load(Ordering::Relaxed),
            #[cfg(feature = "otel")]
            firth_fit_ns: self.firth_fit_ns.load(Ordering::Relaxed),
            fisher_total_ns: self.fisher_total_ns.load(Ordering::Relaxed),
            fisher_count: self.fisher_count.load(Ordering::Relaxed),
            fisher_contingency_and_pvalue_ns: self
                .fisher_contingency_and_pvalue_ns
                .load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, VariantOrientation};

    fn bitmap_from(ids: &[u32]) -> Bitmap {
        let mut bm = Bitmap::new();
        for &id in ids {
            bm.add(id);
        }
        bm
    }

    fn test_harmonization_coding(
        minor_allele_encoded: bool,
        master_n_samples: u32,
    ) -> HarmonizationCoding {
        HarmonizationCoding::new(
            DatasetGenotypeCoding::from_metadata(minor_allele_encoded),
            master_n_samples,
        )
    }

    fn harmonized_qt<'a>(
        variant: &'a ETXRoaringGenotype,
        coding: HarmonizationCoding,
        scratch: &'a mut PairBitmapScratch,
    ) -> Result<&'a ETXRoaringGenotype, VariantCodingMismatch> {
        harmonized_genotype_within(
            variant,
            coding,
            ComplementScope::Master {
                master_n_samples: coding.master_n_samples(),
            },
            scratch,
        )
    }

    fn expect_harmonized_binary(
        variant: &ETXRoaringGenotype,
        cohort: &PhenotypeEligibleCohort,
        cases: &Bitmap,
        nonzero_weight_mask: &Bitmap,
        gate_is_full: bool,
        coding: HarmonizationCoding,
        regression_type: &RegressionType,
        scratch: &mut PairBitmapScratch,
    ) -> HarmonizedPairTableBuild {
        build_harmonized_binary_table(
            variant,
            cohort,
            cases,
            nonzero_weight_mask,
            gate_is_full,
            coding,
            regression_type,
            scratch,
        )
        .expect("valid harmonization coding")
        .expect("non-empty cohort intersection")
    }

    fn test_variant() -> ETXRoaringGenotype {
        ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            bitmap_from(&[1, 4]),
            bitmap_from(&[2, 5]),
            bitmap_from(&[3]),
            VariantOrientation::PROVISIONAL_PLINK,
        )
    }

    fn alt_major_variant_small() -> ETXRoaringGenotype {
        ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            bitmap_from(&[4]),
            bitmap_from(&[0, 1, 2, 3]),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        )
    }

    fn assert_bitmaps_equal(a: &Bitmap, b: &Bitmap) {
        assert_eq!(
            a.cardinality(),
            b.cardinality(),
            "bitmap cardinality mismatch"
        );
        let a_ids: Vec<u32> = a.iter().collect();
        let b_ids: Vec<u32> = b.iter().collect();
        assert_eq!(a_ids, b_ids, "bitmap members mismatch");
    }

    fn expected_hom_ref_bitmap_dense(variant: &ETXRoaringGenotype, master_n: u32) -> Bitmap {
        let mut hom_ref = Bitmap::from_range(0..master_n);
        hom_ref.andnot_inplace(&variant.hets);
        hom_ref.andnot_inplace(&variant.encoded_homs);
        hom_ref.andnot_inplace(&variant.missings);
        hom_ref
    }

    #[test]
    fn hom_ref_bitmap_complement_matches_dense_andnot() {
        let variant = alt_major_variant_small();
        let sparse =
            hom_ref_bitmap_complement(&variant.hets, &variant.encoded_homs, &variant.missings, 5);
        assert_bitmaps_equal(&sparse, &expected_hom_ref_bitmap_dense(&variant, 5));
    }

    #[test]
    fn hom_ref_bitmap_complement_sparse_at_large_master_n() {
        const N: u32 = 5000;
        let mut variant = ETXRoaringGenotype::new("chr1:3250:A:G".to_string());
        for idx in 0..N {
            if ![0, 1, 32, 33].contains(&idx) {
                variant.encoded_homs.add(idx);
            }
        }
        let sparse =
            hom_ref_bitmap_complement(&variant.hets, &variant.encoded_homs, &variant.missings, N);
        assert_bitmaps_equal(&sparse, &expected_hom_ref_bitmap_dense(&variant, N));
        assert_eq!(sparse.cardinality(), 4);
    }

    fn variant_with_counts(n_hom_ref: u32, n_het: u32, n_hom_alt: u32) -> ETXRoaringGenotype {
        let mut hom_ref = Bitmap::new();
        let mut hets = Bitmap::new();
        let mut alt_homs = Bitmap::new();
        let mut idx = 0u32;
        for _ in 0..n_hom_ref {
            hom_ref.add(idx);
            idx += 1;
        }
        for _ in 0..n_het {
            hets.add(idx);
            idx += 1;
        }
        for _ in 0..n_hom_alt {
            alt_homs.add(idx);
            idx += 1;
        }
        ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            hets,
            alt_homs,
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        )
    }

    /// Contingency cells are allele counts over the valid intersect, not
    /// carrier counts: alt = 2*hom_alt + het.
    #[test]
    fn binary_cells_count_alleles_over_the_valid_intersect() {
        let variant = test_variant();
        let cohort_mask = Bitmap::from_range(0..8);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask.clone(), None, |_, _| {});
        let cases = bitmap_from(&[0, 1, 2, 3]);
        let mut scratch = PairBitmapScratch::default();
        let build = expect_harmonized_binary(
            &variant,
            &cohort,
            &cases,
            &cohort_mask,
            true,
            test_harmonization_coding(false, 8),
            &RegressionType::ScoreTest,
            &mut scratch,
        );
        // A carrier count would give 2 alt cases (samples 1 and 2). Allele
        // counts give 3: one from the het, two from the hom-alt.
        assert_eq!(build.table.n_alt_cases, 3);
        assert_eq!(build.table.n_ref_cases, 3);
        assert_eq!(build.table.n_alt_controls, 3);
        assert_eq!(build.table.n_ref_controls, 5);
        assert_eq!(build.table.n_alt_alleles, 6);
        assert_eq!(
            build.table.n_alt_alleles,
            build.table.n_alt_cases + build.table.n_alt_controls
        );
        assert_eq!(build.table.n_cases, 3);
        assert_eq!(build.table.n, 7);
        assert_eq!(build.table.n_gt_missing, 1);
    }

    #[test]
    fn harmonized_table_defaults_to_raw_alt_coding() {
        let n = 100u32;
        let variant = variant_with_counts(10, 30, 60);
        let cohort_mask = Bitmap::from_range(0..n);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask.clone(), None, |_, _| {});
        let cases = Bitmap::from_range(0..50);

        let mut scratch = PairBitmapScratch::default();
        let build = expect_harmonized_binary(
            &variant,
            &cohort,
            &cases,
            &cohort_mask,
            true,
            test_harmonization_coding(false, n),
            &RegressionType::ScoreTest,
            &mut scratch,
        );
        assert!(!build.flipped);

        let counts = compute_binary_allele_counts(
            &scratch.valid_cases,
            &scratch.valid_controls,
            &variant.encoded_homs,
            &variant.hets,
        );
        assert_eq!(build.table.n_alt_cases, counts.alt_cases);
        assert_eq!(build.table.n_alt_controls, counts.alt_controls);
        assert_eq!(build.table.n_ref_cases, counts.ref_cases);
        assert_eq!(build.table.n_ref_controls, counts.ref_controls);
        assert_eq!(
            build.table.n_alt_alleles,
            counts.alt_cases + counts.alt_controls
        );
        assert_eq!(
            build.table.n_ref_alleles,
            counts.ref_cases + counts.ref_controls
        );
    }

    #[test]
    fn aligned_legacy_harmonization_borrows_source_genotype() {
        let n = 8u32;
        let variant = test_variant();
        assert!(variant.encoded_allele_is_alt());
        let cohort_mask = Bitmap::from_range(0..n);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask.clone(), None, |_, _| {});
        let cases = Bitmap::new();

        let mut scratch = PairBitmapScratch::default();
        let build = expect_harmonized_binary(
            &variant,
            &cohort,
            &cases,
            &cohort_mask,
            true,
            test_harmonization_coding(false, n),
            &RegressionType::ScoreTest,
            &mut scratch,
        );

        assert_eq!(build.genotype_slot, HarmonizedGenotypeSlot::Source);
        assert!(std::ptr::eq(
            build.scored_genotype(&variant, &scratch),
            &variant
        ));
    }

    #[test]
    fn mean_genotype_on_valid_samples_matches_manual_counts() {
        let variant = test_variant();
        let valid = bitmap_from(&[1, 2, 4]);
        let n_alt_hom = variant.encoded_homs.and_cardinality(&valid) as f64;
        let n_het = variant.hets.and_cardinality(&valid) as f64;
        let n_missing = variant.missings.and_cardinality(&valid) as f64;
        let expected = compute_mean_genotype_from_counts(
            n_alt_hom,
            n_het,
            n_missing,
            valid.cardinality() as f64,
        );
        let got = mean_genotype_on_valid_samples(&variant, &valid);
        assert!((got - expected).abs() < 1e-12);
    }

    #[test]
    fn mean_genotype_on_valid_samples_respects_missing_in_mask() {
        let variant = test_variant();
        let valid = bitmap_from(&[1, 2, 3, 4, 5]);
        let n_missing = variant.missings.and_cardinality(&valid) as f64;
        assert_eq!(n_missing, 1.0);
        let got = mean_genotype_on_valid_samples(&variant, &valid);
        let expected = compute_mean_genotype_from_counts(
            variant.encoded_homs.and_cardinality(&valid) as f64,
            variant.hets.and_cardinality(&valid) as f64,
            n_missing,
            valid.cardinality() as f64,
        );
        assert!((got - expected).abs() < 1e-12);
        assert!((got - 1.5).abs() < 1e-12);
    }

    #[test]
    fn recode_alt_major_preserves_hets_and_missings() {
        let variant = alt_major_variant_small();
        let recoded = recode_variant_to_minor_allele_genotype(&variant, 5);
        assert_bitmaps_equal(&recoded.hets, &variant.hets);
        assert_bitmaps_equal(&recoded.missings, &variant.missings);
    }

    #[test]
    fn recode_alt_major_hom_ref_becomes_alternate_homs() {
        let variant = alt_major_variant_small();
        let recoded = recode_variant_to_minor_allele_genotype(&variant, 5);
        let expected = expected_hom_ref_bitmap_dense(&variant, 5);
        assert_bitmaps_equal(&recoded.encoded_homs, &expected);
    }

    #[test]
    fn recode_hom_ref_only_places_all_in_alternate_homs() {
        let variant = ETXRoaringGenotype::from_bitmaps(
            "chr1:4:A:G".to_string(),
            Bitmap::new(),
            Bitmap::new(),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let recoded = recode_variant_to_minor_allele_genotype(&variant, 8);
        assert_eq!(recoded.encoded_homs.cardinality(), 8);
        assert_eq!(recoded.hets.cardinality(), 0);
        assert_eq!(recoded.missings.cardinality(), 0);
    }

    /// A universe complement of a scoped bitmap paints an undecoded index as
    /// hom-alt. The within-universe recode does not: it matches the full
    /// complement on the analysed samples and leaves the skipped container
    /// unset.
    #[test]
    fn universe_complement_of_a_scoped_bitmap_paints_undecoded_indices() {
        use empiroar_genotype_io::container_scope::{ContainerScope, CONTAINER_WIDTH};

        let master = CONTAINER_WIDTH * 2;
        let mut stored = ETXRoaringGenotype::new("chr1:1:A:G".to_string());
        stored.hets.add(3);
        let mut recoded = ETXRoaringGenotype::new(String::new());
        recode_variant_to_minor_allele_genotype_into(&stored, master, &mut recoded);
        let outside = CONTAINER_WIDTH + 9;
        assert!(
            recoded.encoded_homs.contains(outside),
            "the universe complement paints a container the scope did not decode"
        );
        let keep = Bitmap::from_range(0..10);
        let scope = ContainerScope::from_samples(&keep, master);
        assert!(!scope.is_full());
        assert!(scope
            .materialized_ranges(master)
            .iter()
            .all(|range| !range.contains(&outside)));

        let mut within = ETXRoaringGenotype::new(String::new());
        recode_variant_to_minor_allele_genotype_within(&stored, &keep, &mut within);
        assert!(
            !within.encoded_homs.contains(outside),
            "a within-universe recode leaves the skipped container unset"
        );
        let mut full_in_scope = recoded.encoded_homs.clone();
        full_in_scope.and_inplace(&keep);
        assert_eq!(within.encoded_homs, full_in_scope);
    }

    #[test]
    fn recode_alt_major_at_large_master_n() {
        const N: u32 = 5000;
        let mut variant = ETXRoaringGenotype::new("chr1:3250:A:G".to_string());
        for idx in 0..N {
            if ![0, 1, 32, 33].contains(&idx) {
                variant.encoded_homs.add(idx);
            }
        }
        let valid = Bitmap::from_range(0..N);
        let mean_pre = mean_genotype_on_valid_samples(&variant, &valid);
        assert!(mean_pre > 1.0);

        let recoded = recode_variant_to_minor_allele_genotype(&variant, N);
        assert_bitmaps_equal(&recoded.hets, &variant.hets);
        assert_bitmaps_equal(&recoded.missings, &variant.missings);
        assert_bitmaps_equal(
            &recoded.encoded_homs,
            &expected_hom_ref_bitmap_dense(&variant, N),
        );

        let n_minor_alt_alleles =
            2 * recoded.encoded_homs.and_cardinality(&valid) + recoded.hets.and_cardinality(&valid);
        let n_minor_ref_alleles = 2
            * (valid.cardinality()
                - recoded.encoded_homs.and_cardinality(&valid)
                - recoded.hets.and_cardinality(&valid)
                - recoded.missings.and_cardinality(&valid))
            + recoded.hets.and_cardinality(&valid);
        assert_eq!(n_minor_alt_alleles, 8);
        assert_eq!(n_minor_ref_alleles, 9992);
    }

    #[test]
    fn row_effective_mac_filter_is_inclusive_at_boundaries() {
        assert_eq!(
            evaluate_row_effective_mac_filter(10, Some(10), Some(10)),
            EffectiveMacFilterDecision::Pass
        );
    }

    #[test]
    fn row_effective_mac_filter_rejects_below_min() {
        assert_eq!(
            evaluate_row_effective_mac_filter(9, Some(10), None),
            EffectiveMacFilterDecision::BelowMin
        );
    }

    #[test]
    fn row_effective_mac_filter_rejects_above_max() {
        assert_eq!(
            evaluate_row_effective_mac_filter(11, None, Some(10)),
            EffectiveMacFilterDecision::AboveMax
        );
    }

    #[test]
    fn gate_row_effective_mac_records_decisions_in_stats() {
        let mut stats = super::super::RowEffectiveMacFilterStats::default();
        assert!(!gate_row_effective_mac(8, Some(9), None, &mut stats));
        assert!(gate_row_effective_mac(8, Some(8), Some(8), &mut stats));
        assert!(!gate_row_effective_mac(9, None, Some(8), &mut stats));

        assert_eq!(stats.dropped_below_min, 1);
        assert_eq!(stats.dropped_above_max, 1);
        assert_eq!(stats.total_dropped(), 2);
    }

    #[test]
    fn mean_genotype_uses_non_missing_denominator() {
        let variant = test_variant();
        // valid set covers 5 samples; the variant has 1 missing inside.
        let n_alt_hom = variant.encoded_homs.cardinality() as f64;
        let n_het = variant.hets.cardinality() as f64;
        let n_missing = 1.0;
        let n_total = 5.0;
        // (2*2 + 2) / 4 non-missing = 1.5
        let mean = compute_mean_genotype_from_counts(n_alt_hom, n_het, n_missing, n_total);
        assert!((mean - 1.5).abs() < 1e-12);
    }

    #[test]
    fn resolve_genotype_mean_imputes_missing() {
        let variant = test_variant();
        let mean = 1.5;
        let g_missing = resolve_genotype_from_variant(&variant, 3, mean);
        assert!((g_missing - mean).abs() < 1e-12);
    }

    #[test]
    fn resolve_variant_and_bitmap_paths_match() {
        let variant = test_variant();
        let mean = 1.5;

        for sample in 0_u32..=6_u32 {
            let from_variant = resolve_genotype_from_variant(&variant, sample, mean);
            let from_bitmaps = resolve_genotype_from_bitmaps(
                &variant.encoded_homs,
                &variant.hets,
                &variant.missings,
                sample,
                mean,
            );
            assert_eq!(from_variant, from_bitmaps);
        }
    }

    #[test]
    fn monomorphic_detects_all_hom_ref() {
        assert!(is_monomorphic_regression_counts(0, 0, 0, 25));
    }

    #[test]
    fn monomorphic_detects_all_het() {
        assert!(is_monomorphic_regression_counts(0, 25, 0, 25));
    }

    #[test]
    fn monomorphic_detects_all_hom_alt() {
        assert!(is_monomorphic_regression_counts(25, 0, 0, 25));
    }

    #[test]
    fn monomorphic_rejects_mixed_genotype_classes() {
        assert!(!is_monomorphic_regression_counts(5, 7, 0, 25));
    }

    #[test]
    fn monomorphic_treats_all_missing_as_insufficient_information() {
        assert!(is_monomorphic_regression_counts(0, 0, 25, 25));
    }

    #[test]
    fn monomorphic_rejects_inconsistent_count_geometry() {
        // Inconsistent geometry should never occur in production (counts are
        // built from bitmap intersections), but guardrails prevent accidental
        // classification as monomorphic in malformed inputs.
        assert!(!is_monomorphic_regression_counts(20, 20, 0, 25));
    }

    #[test]
    fn harmonized_qt_swapped_storage_decodes_before_regression_counts() {
        let n = 4u32;
        let swapped = ETXRoaringGenotype::from_bitmaps(
            "chr1:2:A:G".to_string(),
            bitmap_from(&[1]),
            bitmap_from(&[0]),
            bitmap_from(&[2]),
            VariantOrientation {
                encoded_allele_is_alt: false,
                encoded_allele_flip: false,
            },
        );
        let cohort_mask = Bitmap::from_range(0..n);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask, None, |_, _| {});

        let naive_alt_hom = swapped.encoded_homs.and_cardinality(cohort.mask()) as u32;
        assert_eq!(
            naive_alt_hom, 1,
            "swapped storage stores ref hom in alt slot"
        );

        let mut scratch = PairBitmapScratch::default();
        let scored = harmonized_qt(&swapped, test_harmonization_coding(false, n), &mut scratch)
            .expect("valid harmonization coding");

        // Canonical alt-hom is sample 3; het@1; ref@0 on three non-missing samples.
        assert_eq!(scored.encoded_homs.and_cardinality(cohort.mask()), 1);
        assert_eq!(scored.hets.and_cardinality(cohort.mask()), 1);
        assert_eq!(scored.missings.and_cardinality(cohort.mask()), 1);
        assert!(
            scored.encoded_homs.contains(3),
            "harmonized genotype must mark parquet alt hom at sample 3"
        );
        assert!(
            !scored.encoded_homs.contains(0),
            "harmonized genotype must not treat swapped ref hom as alt hom"
        );
    }

    #[test]
    fn harmonized_qt_minor_encoded_no_flip_uses_source_alt_dosages() {
        let n = 8u32;
        // `encoded_allele_is_alt` is false, so sample 6 in `encoded_homs` is
        // the REF hom. The implicit ALT hom is the sample in none of the three
        // bitmaps. This coding does not decode, so `scored` is the input.
        let swapped = ETXRoaringGenotype::from_bitmaps(
            "chr1:2:C:T".to_string(),
            bitmap_from(&[0, 1, 2]),
            bitmap_from(&[6]),
            bitmap_from(&[7]),
            VariantOrientation {
                encoded_allele_is_alt: false,
                encoded_allele_flip: false,
            },
        );
        let mut scratch = PairBitmapScratch::default();
        let scored = harmonized_qt(&swapped, test_harmonization_coding(true, n), &mut scratch)
            .expect("valid harmonization coding");
        assert!(
            std::ptr::eq(scored, &swapped),
            "tier-A no-flip does not decode; scored is the input"
        );
        let mean = 0.75;
        let parquet_alt = ParquetAltCoded::from_harmonized_genotype(scored);
        let dosages: Vec<f64> = (0..n)
            .map(|sample| resolve_genotype_from_parquet_alt(parquet_alt, sample, mean))
            .collect();
        assert_eq!(dosages[0..7], vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0]);
        assert!((dosages[7] - mean).abs() < 1e-12);
    }

    #[test]
    fn harmonized_bt_minor_encoded_no_flip_uses_source_alt_dosages() {
        let n = 8u32;
        let swapped = ETXRoaringGenotype::from_bitmaps(
            "chr1:2:C:T".to_string(),
            bitmap_from(&[0, 1, 2]),
            bitmap_from(&[6]),
            bitmap_from(&[7]),
            VariantOrientation {
                encoded_allele_is_alt: false,
                encoded_allele_flip: false,
            },
        );
        let cohort_mask = Bitmap::from_range(0..n);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask.clone(), None, |_, _| {});
        let cases = Bitmap::new();

        let mut scratch = PairBitmapScratch::default();
        let build = expect_harmonized_binary(
            &swapped,
            &cohort,
            &cases,
            cohort.mask(),
            true,
            test_harmonization_coding(true, n),
            &RegressionType::ScoreTest,
            &mut scratch,
        );
        assert_eq!(
            build.genotype_slot,
            HarmonizedGenotypeSlot::Source,
            "tier-A no-flip storage is already ALT-coded"
        );
        let parquet_alt = build.scored_parquet_alt(&swapped, &scratch);
        let scored = build.scored_genotype(&swapped, &scratch);
        let mean = compute_mean_genotype_from_counts(
            scored.encoded_homs.and_cardinality(cohort.mask()) as f64,
            scored.hets.and_cardinality(cohort.mask()) as f64,
            swapped.missings.and_cardinality(cohort.mask()) as f64,
            cohort.count() as f64,
        );
        let dosages: Vec<f64> = (0..n)
            .map(|sample| resolve_genotype_from_parquet_alt(parquet_alt, sample, mean))
            .collect();
        assert_eq!(dosages[0..7], vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0]);
    }

    #[test]
    fn harmonized_bt_rejects_tier_a_flip_without_minor_encoding() {
        use empiroar_core::genotype_orientation::encode_to_minor_allele_into;

        let n = 4u32;
        let source = variant_with_counts(0, 1, 2);
        let mut encoded = ETXRoaringGenotype::new(source.variant_id.clone());
        let flip = encode_to_minor_allele_into(&source, true, None, n, &mut encoded);
        encoded.set_encoded_allele_flip(flip);
        assert!(flip);

        let cohort_mask = Bitmap::from_range(0..n);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask.clone(), None, |_, _| {});
        let cases = Bitmap::new();
        let mut scratch = PairBitmapScratch::default();
        let result = build_harmonized_binary_table(
            &encoded,
            &cohort,
            &cases,
            cohort.mask(),
            true,
            test_harmonization_coding(false, n),
            &RegressionType::ScoreTest,
            &mut scratch,
        );
        let err = match result {
            Err(err) => err,
            Ok(_) => panic!("expected tier-A coding mismatch"),
        };
        assert!(err.encoded_allele_flip);
        assert!(!err.minor_allele_encoded);
    }

    #[test]
    fn harmonized_qt_tier_a_flip_storage_decodes() {
        use empiroar_core::genotype_orientation::encode_to_minor_allele_into;

        let n = 4u32;
        let source = variant_with_counts(0, 1, 2);
        let mut encoded = ETXRoaringGenotype::new(source.variant_id.clone());
        let flip = encode_to_minor_allele_into(&source, true, None, n, &mut encoded);
        encoded.set_encoded_allele_flip(flip);
        assert!(flip);

        let mut scratch = PairBitmapScratch::default();
        let scored = harmonized_qt(&encoded, test_harmonization_coding(true, n), &mut scratch)
            .expect("valid harmonization coding");
        assert_dosages_match_golden(
            |sample| resolve_genotype_from_variant(scored, sample, 0.0),
            &[(0, 1.0), (1, 2.0), (2, 2.0), (3, 0.0)],
            "tier-A QT harmonized dosages",
        );
    }

    #[test]
    fn harmonized_qt_rejects_tier_a_flip_without_minor_encoding() {
        use empiroar_core::genotype_orientation::encode_to_minor_allele_into;

        let n = 4u32;
        let source = variant_with_counts(0, 1, 2);
        let mut encoded = ETXRoaringGenotype::new(source.variant_id.clone());
        let flip = encode_to_minor_allele_into(&source, true, None, n, &mut encoded);
        encoded.set_encoded_allele_flip(flip);
        assert!(flip);

        let mut scratch = PairBitmapScratch::default();
        let result = harmonized_qt(&encoded, test_harmonization_coding(false, n), &mut scratch);
        let err = match result {
            Err(err) => err,
            Ok(_) => panic!("expected tier-A coding mismatch"),
        };
        assert!(err.encoded_allele_flip);
        assert!(!err.minor_allele_encoded);
    }

    fn assert_dosages_match_golden(
        dosages: impl Fn(u32) -> f64,
        golden: &[(u32, f64)],
        context: &str,
    ) {
        for &(sample, expected) in golden {
            let got = dosages(sample);
            assert!(
                (got - expected).abs() < 1e-12,
                "{context}: sample {sample} got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn harmonized_qt_aligned_storage_is_scored_in_place() {
        let n = 100u32;
        let variant = variant_with_counts(60, 30, 10);
        let mut scratch = PairBitmapScratch::default();
        let scored = harmonized_qt(&variant, test_harmonization_coding(false, n), &mut scratch)
            .expect("valid harmonization coding");
        assert!(std::ptr::eq(scored, &variant));
    }

    #[test]
    fn collect_quantitative_valid_samples_excludes_missing_nonfinite_and_covariate_gaps() {
        let ancestry = [0usize, 1, 2, 3, 4];
        let values = Array1::from_vec(vec![1.0, f64::NAN, 3.0, 4.0, 5.0]);
        // idx2 missing via mask; idx1 non-finite value; idx3 covariate gap.
        let missing_mask = vec![false, false, true, false, false];
        let mut covariates = Array2::ones((5, 1));
        covariates[[3, 0]] = f64::NAN;

        let (valid_indices, valid_values, qt_present) =
            collect_quantitative_valid_samples(&ancestry, &values, &missing_mask, &covariates);

        assert_eq!(valid_indices, vec![0, 4]);
        assert_eq!(valid_values, vec![1.0, 5.0]);
        assert!(qt_present.contains(0));
        assert!(qt_present.contains(4));
        assert!(!qt_present.contains(1));
        assert!(!qt_present.contains(2));
        assert!(!qt_present.contains(3));
        assert_eq!(qt_present.cardinality(), 2);
    }

    #[test]
    fn collect_quantitative_valid_samples_skips_out_of_range_ancestry_indices() {
        // Ancestry indices beyond the value/mask arrays must be ignored rather
        // than panic, since ancestry membership and phenotype coverage are
        // independent inputs.
        let ancestry = [0usize, 7];
        let values = Array1::from_vec(vec![2.0, 4.0]);
        let missing_mask = vec![false, false];
        let covariates = Array2::ones((2, 1));

        let (valid_indices, valid_values, qt_present) =
            collect_quantitative_valid_samples(&ancestry, &values, &missing_mask, &covariates);

        assert_eq!(valid_indices, vec![0]);
        assert_eq!(valid_values, vec![2.0]);
        assert_eq!(qt_present.cardinality(), 1);
    }

    #[test]
    fn add_phenotype_chunk_saturates_instead_of_wrapping() {
        let acc = SampleSetTestTimingAccumulator::default();
        let duration = std::time::Duration::from_nanos(u64::MAX / 2 + 2);
        acc.add_phenotype_chunk("pheno", duration);
        acc.add_phenotype_chunk("pheno", duration);
        assert_eq!(
            acc.phenotype_chunk_ns().get("pheno").copied(),
            Some(u64::MAX)
        );
    }

    #[test]
    fn add_phenotype_chunk_concurrent_adds_are_not_dropped() {
        let acc = Arc::new(SampleSetTestTimingAccumulator::default());
        let adds = 1_000_000u64;
        let mut handles = Vec::new();
        for _ in 0..2 {
            let acc = Arc::clone(&acc);
            handles.push(std::thread::spawn(move || {
                let duration = std::time::Duration::from_nanos(1);
                for _ in 0..adds {
                    acc.add_phenotype_chunk("pheno", duration);
                }
            }));
        }
        for handle in handles {
            handle.join().expect("adder thread");
        }
        assert_eq!(
            acc.phenotype_chunk_ns().get("pheno").copied(),
            Some(adds * 2)
        );
    }

    /// N tasks for one phenotype sum exactly when each adds into a slot
    /// resolved before the parallel section. The map mutex is not the
    /// synchronization point.
    #[test]
    fn pre_resolved_phenotype_chunk_slots_sum_without_the_map_lock() {
        let acc = Arc::new(SampleSetTestTimingAccumulator::default());
        let slot = acc.phenotype_chunk_slot("pheno");
        let tasks = 8u64;
        let adds_per_task = 100_000u64;
        let mut handles = Vec::new();
        for _ in 0..tasks {
            let slot = Arc::clone(&slot);
            handles.push(std::thread::spawn(move || {
                let duration = std::time::Duration::from_nanos(1);
                for _ in 0..adds_per_task {
                    SampleSetTestTimingAccumulator::add_phenotype_chunk_to_slot(&slot, duration);
                }
            }));
        }
        for handle in handles {
            handle.join().expect("slot adder thread");
        }
        assert_eq!(
            acc.phenotype_chunk_ns().get("pheno").copied(),
            Some(tasks * adds_per_task)
        );
        assert_eq!(slot.load(Ordering::Relaxed), tasks * adds_per_task);
    }
}
