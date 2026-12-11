//!
//! Score-path Firth fallback and forced `reprocess_variant_with_firth` consume
//! the scored genotype. Harmonization has already decoded it to parquet ALT.
//! Dense Firth fits that dosage and writes an ALT-oriented beta. Sparse Firth
//! fits the rare allele: when stored ALT is major it walks the rare REF
//! homozygotes as carriers and negates beta once before the row is stamped.
//! Score never sees that complement. SPA builds the same complement
//! internally and restores the stored-ALT sign before the row is written, so
//! neither changes the emitted ALT-framed row. A second complement at this
//! boundary would test the opposite allele from the score path.

/// Scored genotype whose `encoded_homs` store parquet ALT homozygotes.
///
/// Production wraps [`HarmonizedPairTableBuild::scored_genotype`]. That view
/// has already been decoded; wrapping it must not decode again. [`Self::decode`]
/// is the test-only raw-row constructor and runs `alt_coded_for_analysis` itself.
#[derive(Debug, Clone, Copy)]
pub(super) struct StoredAltGenotype<'a> {
    genotype: &'a ETXRoaringGenotype,
}

impl<'a> StoredAltGenotype<'a> {
    /// Wrap the scored genotype. Does not complement.
    ///
    /// Harmonization is the only decode. A second complement of a swapped
    /// source row would flip the allele the score path just tested.
    #[inline]
    pub(super) fn from_scored(genotype: &'a ETXRoaringGenotype) -> Self {
        Self { genotype }
    }

    /// Decode a raw storage row to stored ALT against the dataset coding.
    ///
    /// `scratch` is borrowed only when the row needs a complement. An already
    /// aligned row is returned without cloning, so a second decode of a
    /// canonicalized view is not this constructor's job. Production does not
    /// call this: every Firth entry already holds a scored genotype. The
    /// swapped-row test is the caller, so a release build does not keep it.
    #[cfg(test)]
    #[inline]
    pub(super) fn decode(
        coding: empiroar_core::genotype_orientation::DatasetGenotypeCoding,
        stored: &'a ETXRoaringGenotype,
        master_n_samples: u32,
        scratch: &'a mut ETXRoaringGenotype,
    ) -> Result<Self, empiroar_core::genotype_orientation::VariantCodingMismatch> {
        let alt_coded = coding.alt_coded_for_analysis(stored, master_n_samples, scratch)?;
        Ok(Self {
            genotype: alt_coded.genotype(),
        })
    }

    #[inline]
    pub(super) fn genotype(self) -> &'a ETXRoaringGenotype {
        self.genotype
    }
}

#[inline(always)]
pub(super) fn sample_deviance(y: f64, pi: f64) -> f64 {
    let p = pi.clamp(1e-15, 1.0 - 1e-15);
    -2.0 * (y * p.ln() + (1.0 - y) * (1.0 - p).ln())
}

use super::*;
use crate::entities::ResultStatus;
use crate::firth::sparse_carrier::FirthNullMoments;
use empiroar_core::genetic_utils::ETXRoaringGenotype;

/// One pair's Firth null state, held by the projection it was gathered on:
/// the Firth null offsets at the projection's samples, in projection order,
/// and the null moments the sparse carrier path reads, built by the first
/// sparse fit. It is read through [`FirthOnProjection`].
pub(crate) struct FirthNull {
    offsets: Array1<f64>,
    moments: std::sync::OnceLock<FirthNullMoments>,
    #[cfg(test)]
    moments_builds: std::sync::atomic::AtomicUsize,
}

impl FirthNull {
    fn new(offsets: Array1<f64>) -> Self {
        Self {
            offsets,
            moments: Default::default(),
            #[cfg(test)]
            moments_builds: Default::default(),
        }
    }

    /// `fit`'s offsets at `projection_samples`, the master indices of the
    /// projection's rows, or the first sample without a finite offset.
    pub(super) fn at_samples(
        fit: &crate::entities::FirthNullFit,
        projection_samples: &[usize],
    ) -> Result<Self, String> {
        let offsets = projection_samples
            .iter()
            .map(|&master_idx| {
                fit.dense_indexing
                    .dense_for(master_idx)
                    .and_then(|dense_idx| fit.firth_offset.get(dense_idx).copied())
                    .filter(|offset| offset.is_finite())
                    .ok_or_else(|| format!("Non-finite Firth offset for sample index {master_idx}"))
            })
            .collect::<Result<Array1<f64>, String>>()?;
        Ok(Self::new(offsets))
    }

    #[cfg(test)]
    pub(crate) fn from_offsets(offsets: Array1<f64>) -> Self {
        Self::new(offsets)
    }
}

impl std::fmt::Debug for FirthNull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FirthNull")
            .field("offsets", &self.offsets)
            .field("moments_built", &self.moments.get().is_some())
            .finish()
    }
}

/// Why a projection holds no Firth null state.
#[derive(Debug, Clone)]
pub(crate) enum FirthNullError {
    /// No Firth null fit for the pair.
    NotPrecomputed,
    /// The pair's Firth null key holds a standard logistic fit.
    NotFirth,
    /// A projection sample has no finite Firth offset. Holds the error the
    /// pair's Firth rows carry, built once when the projection was.
    Unprepared(Arc<GwasError>),
}

impl FirthNullError {
    /// The error the pair's Firth rows on `chromosome` carry. Without LOCO
    /// one projection serves every chromosome, so a missing fit is named on
    /// the rows' chromosome, not the one the projection was built on.
    pub(super) fn row_error(
        &self,
        processor: &VectorizedBatchProcessor,
        phenotype_id: &str,
        sample_set_id: &str,
        chromosome: &str,
    ) -> Arc<GwasError> {
        let detail = match self {
            Self::Unprepared(error) => return Arc::clone(error),
            Self::NotPrecomputed => {
                super::null_model::null_model_not_precomputed(phenotype_id, sample_set_id, chromosome)
            }
            Self::NotFirth => format!(
                "Expected Firth null model but found standard logistic model for phenotype '{phenotype_id}' ancestry '{sample_set_id}' chr '{chromosome}'"
            ),
        };
        firth_row_error(processor, GwasErrorKind::FirthMissingOffsets, detail)
    }
}

/// `kind` with `detail`, or `FirthProcessorUnavailable` when the processor
/// has no Firth backend: that cause wins over any state the pair is in.
pub(super) fn firth_row_error(
    processor: &VectorizedBatchProcessor,
    kind: GwasErrorKind,
    detail: String,
) -> Arc<GwasError> {
    Arc::new(match processor.firth_processor {
        None => GwasError::from_kind(GwasErrorKind::FirthProcessorUnavailable),
        Some(_) => GwasError::new(kind, Some(detail)),
    })
}

/// A projection's Firth null state, read together with that projection.
#[derive(Clone, Copy)]
pub(crate) struct FirthOnProjection<'a> {
    projection: &'a PrecomputedProjection,
    null: &'a FirthNull,
}

impl PrecomputedProjection {
    pub(crate) fn firth_null(&self) -> Result<FirthOnProjection<'_>, &FirthNullError> {
        self.firth.as_ref().map(|null| FirthOnProjection {
            projection: self,
            null,
        })
    }
}

impl<'a> FirthOnProjection<'a> {
    pub(crate) fn projection(self) -> &'a PrecomputedProjection {
        self.projection
    }

    pub(crate) fn offsets(self) -> &'a Array1<f64> {
        &self.null.offsets
    }

    pub(super) fn moments(self) -> &'a FirthNullMoments {
        self.null.moments.get_or_init(|| {
            #[cfg(test)]
            self.null
                .moments_builds
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            compute_firth_null_moments(self.projection, &self.null.offsets)
        })
    }

    #[cfg(test)]
    pub(crate) fn moments_builds(self) -> usize {
        self.null
            .moments_builds
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[inline]
pub(super) fn firth_failure_result(
    mut base_result: AssociationResult,
    reason: &GwasError,
) -> AssociationResult {
    base_result.p_value = f64::NAN;
    base_result.firth_p_value = None;
    // A NaN headline is not backed by the score statistic this row still
    // carries. Clear it here, before finalize_with_fisher_fallback, so a path
    // that skips finalize cannot emit the score chi-square beside a NaN p.
    base_result.chi_square = None;
    base_result.error_kind = Some(reason.kind());
    base_result.error_details = Some(reason.to_error_details());
    base_result.refresh_result_status();
    base_result
}

/// Stamp a converged Firth fit onto an existing row in place, promoting it to
/// `FirthRegression` provenance. Mutating the base row (rather than rebuilding)
/// is the single source of truth for which upstream fields survive the headline
/// transition: score/SPA p-values, companion Fisher, contingency OR, error
/// annotations, and forced-Firth flags carry through untouched. Every Firth
/// success (inline rows and cross-ancestry reprocess, both through
/// `fit_firth_row`) funnels through here so they cannot drift on field
/// retention.
///
/// A converged row stores the LRT width. At or below the chi-square floor the
/// helper keeps a finite curvature SE. Above the floor, an inversion that is
/// not a positive finite f32 is a non-convergence.
#[inline]
pub(super) fn firth_success_result(
    mut base_result: AssociationResult,
    firth: &crate::streaming_firth::StreamingFirthResult,
) -> AssociationResult {
    let beta = firth.beta as f32;
    let wald_se = firth.standard_error as f32;
    // A converged fit without a finite LRT chi-square is not a Firth row.
    // Do not fall back to the score chi-square the base row may still carry.
    if !firth.chi_square.is_finite() {
        return firth_failure_result(
            base_result,
            &GwasError::from_kind(GwasErrorKind::FirthNonConvergence),
        );
    }
    let standard_error =
        crate::headline_effect::firth_lrt_standard_error(beta, firth.chi_square, wald_se);
    // genotype_standard_error returns NaN when information is at or below
    // 1e-6. The LRT helper returns the curvature SE at or below the
    // chi-square floor. Above the floor, an inversion that is not a positive
    // finite f32 returns NaN, including a stored beta of zero. A non-finite
    // SE is not a converged Firth row, and the Firth headline must not be
    // stamped before that check.
    if !standard_error.is_finite() {
        return firth_failure_result(
            base_result,
            &GwasError::from_kind(GwasErrorKind::FirthNonConvergence),
        );
    }
    base_result.p_value = firth.p_value;
    base_result.firth_p_value = Some(firth.p_value);
    base_result.firth_beta = Some(beta);
    base_result.firth_odds_ratio = Some(firth.odds_ratio as f32);
    base_result.beta = Some(beta);
    base_result.standard_error = Some(standard_error);
    // max(0) is lossless: lrt_pvalue_one_df already maps chi2 < 0 to p = 1.
    base_result.chi_square = Some(firth.chi_square.max(0.0));
    base_result.regression_type = RegressionType::FirthRegression;
    base_result
}

#[path = "firth_path_carriers.rs"]
mod firth_path_carriers;
#[path = "firth_path_fallback.rs"]
mod firth_path_fallback;
#[path = "firth_path_fit.rs"]
mod firth_path_fit;

#[cfg(test)]
pub(crate) use firth_path_carriers::dense_fit_on_stored_alt;
pub(crate) use firth_path_carriers::{
    build_sparse_carrier_inputs, compute_firth_null_moments, minor_allele_count_in_projection,
    restore_stored_alt_effect, use_sparse_firth_carrier_path,
};
pub(crate) use firth_path_fallback::{
    firth_reprocess_target, fit_firth_row, reprocess_variant_with_firth, FirthReprocessTarget,
};
#[cfg(test)]
pub(crate) use firth_path_fit::build_dense_residualized_inputs;
pub(crate) use firth_path_fit::fit_firth_with_canonical_compact_carriers;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn base_result(regression_type: RegressionType) -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "chr1:123:A:G".to_string(),
                phenotype_id: Arc::from("phe1"),
            },
            sample_set_id: Arc::from("pop1"),
            chromosome: Arc::from("chr1"),
            position: 123,
            p_value: 0.02,
            score_p_value: Some(0.02),
            firth_p_value: None,
            spa_p_value: None,
            fe_p_value: None,
            error_details: None,
            error_kind: None,
            result_status: ResultStatus::Ok,
            score_beta: Some(0.3_f32),
            firth_beta: None,
            score_odds_ratio: Some(1.2_f32),
            firth_odds_ratio: None,
            contingency_odds_ratio: Some(1.2_f32),
            beta: Some(0.3_f32),
            standard_error: None,
            chi_square: Some(4.1),
            score_statistic: Some(2.0),
            score_variance: Some(0.9),
            regression_type,
            table: BinaryContingencyTable {
                n_alt_cases: 1,
                n_alt_controls: 1,
                n_ref_cases: 9,
                n_ref_controls: 9,
                n: 10,
                n_cases: 5,
                n_controls: 5,
                n_alt_alleles: 2,
                n_ref_alleles: 18,
                min_cell_count: 1,
                n_gt_missing: 0,
            },
            forced_firth: Some(true),
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        }
    }

    /// A converged Firth row reports the LRT statistic, not the score
    /// statistic the base row was built with.
    #[test]
    fn firth_success_sets_lrt_chi_square_not_score() {
        let base = base_result(RegressionType::ScoreTest);
        assert_eq!(base.chi_square, Some(4.1));
        let firth = crate::streaming_firth::StreamingFirthResult {
            beta: 0.4,
            standard_error: 0.1,
            p_value: 0.01,
            odds_ratio: 0.4_f64.exp(),
            chi_square: 6.25,
            converged: true,
        };
        let row = super::firth_success_result(base, &firth);
        assert_eq!(row.regression_type, RegressionType::FirthRegression);
        assert_eq!(row.chi_square, Some(6.25));
        assert_eq!(row.p_value, 0.01);
    }

    fn converged_firth(
        beta: f64,
        wald_se: f64,
        chi_square: f64,
    ) -> crate::streaming_firth::StreamingFirthResult {
        crate::streaming_firth::StreamingFirthResult {
            beta,
            standard_error: wald_se,
            p_value: 0.01,
            odds_ratio: beta.exp(),
            chi_square,
            converged: true,
        }
    }

    /// `|beta / standard_error|` matches `sqrt(chi_square)` on the stored f32
    /// pair when chi-square is above the floor.
    #[test]
    fn firth_success_standard_error_matches_chi_square() {
        let beta = 0.1_f64 + f64::from_bits(1);
        let wald_se = 0.2_f64;
        let chi_square = 6.25_f64;
        let firth = converged_firth(beta, wald_se, chi_square);

        let row = super::firth_success_result(base_result(RegressionType::ScoreTest), &firth);

        let beta32 = row.beta.expect("converged Firth writes beta");
        let se = row.standard_error.expect("converged Firth writes SE");
        let z = f64::from(beta32) / f64::from(se);
        let target = chi_square.sqrt();
        let rel = (z.abs() - target).abs() / target.max(1.0);
        assert!(
            rel <= 1e-6,
            "LRT pair must satisfy |beta/se - sqrt(chi2)| / max(sqrt(chi2), 1) <= 1e-6, rel={rel}"
        );
        assert!(se > 0.0 && se.is_finite());
        assert_ne!(se.to_bits(), (wald_se as f32).to_bits());
        assert_eq!(row.chi_square, Some(chi_square));
        assert_eq!(
            row.firth_odds_ratio,
            Some(f64::from(beta32).exp() as f32),
            "the stored odds ratio is exp of the stored f32 beta"
        );
    }

    /// The written odds ratio is `exp` of the stored f32 beta, not a separate
    /// cast of the f64 reciprocal. Past the f32 overflow bound those two
    /// casts stop being inverses: a finite beta of 100 stores an infinite
    /// odds ratio either way, and a beta just below the bound must still
    /// match `exp` of the value the row kept.
    #[test]
    fn firth_odds_ratio_is_exp_of_stored_f32_beta() {
        for beta in [1.5_f64, -1.5, 20.0, -20.0, 80.0, -80.0, 100.0, -100.0] {
            let row = super::firth_success_result(
                base_result(RegressionType::ScoreTest),
                &converged_firth(beta, 0.2, 4.0),
            );
            let stored = row.beta.expect("beta");
            let odds = row.firth_odds_ratio.expect("odds ratio");
            assert_eq!(
                odds.to_bits(),
                (f64::from(stored).exp() as f32).to_bits(),
                "beta {beta} stored {stored} odds {odds}"
            );
        }
    }

    #[test]
    fn firth_success_below_floor_keeps_finite_curvature_se() {
        let firth = converged_firth(0.25, 0.08, crate::headline_effect::CHI_SQUARE_FLOOR);
        let row = super::firth_success_result(base_result(RegressionType::ScoreTest), &firth);
        let se = row.standard_error.expect("floor keeps the curvature SE");
        assert_eq!(se.to_bits(), (0.08_f64 as f32).to_bits());
        assert!(se > 0.0);
        assert_eq!(
            row.chi_square,
            Some(crate::headline_effect::CHI_SQUARE_FLOOR)
        );
        assert_eq!(row.regression_type, RegressionType::FirthRegression);
        assert!(row.firth_beta.is_some());
        assert!(row.firth_p_value.is_some());
    }

    /// Chi-square above the floor whose inversion is not a positive finite
    /// f32 is a non-convergence. Zero beta is that inversion; so is a cast
    /// that flushes or overflows.
    #[test]
    fn firth_success_above_floor_without_positive_finite_width_is_nonconvergence() {
        let just_above = crate::headline_effect::CHI_SQUARE_FLOOR.next_up();
        // 1e38 survives the f32 cast inside firth_success_result. Divided by
        // sqrt(just_above) that width casts to +inf, which is not a stored SE.
        assert!((1e38_f64 as f32).is_finite());
        for (beta, chi_square) in [(0.0, 6.25), (0.1, 1e90), (1e38, just_above)] {
            let firth = converged_firth(beta, 0.08, chi_square);
            let row = super::firth_success_result(base_result(RegressionType::ScoreTest), &firth);
            assert_eq!(
                row.error_kind,
                Some(GwasErrorKind::FirthNonConvergence),
                "beta={beta} chi={chi_square}"
            );
            assert!(row.standard_error.is_none(), "beta={beta}");
            assert!(row.firth_beta.is_none(), "beta={beta}");
            assert!(row.firth_p_value.is_none(), "beta={beta}");
            assert!(row.firth_odds_ratio.is_none(), "beta={beta}");
            assert!(row.p_value.is_nan(), "beta={beta}");
            assert_ne!(row.regression_type, RegressionType::FirthRegression);
        }
    }

    #[test]
    fn firth_success_with_non_finite_curvature_se_fails_instead_of_storing_nan() {
        let firth = converged_firth(0.4, f64::NAN, 6.25);
        let row = super::firth_success_result(base_result(RegressionType::ScoreTest), &firth);
        assert_ne!(row.regression_type, RegressionType::FirthRegression);
        assert!(
            row.standard_error.map_or(true, |se| !se.is_finite()),
            "a NaN curvature fit must not store a finite SE"
        );
    }

    #[test]
    fn firth_success_without_finite_chi_square_is_nonconvergence() {
        let mut firth = converged_firth(0.4, 0.1, 6.25);
        firth.chi_square = f64::NAN;
        let row = super::firth_success_result(base_result(RegressionType::ScoreTest), &firth);
        assert!(row.chi_square.is_none());
        assert!(row.standard_error.is_none());
        assert!(row.p_value.is_nan());
        assert_eq!(row.error_kind, Some(GwasErrorKind::FirthNonConvergence));
    }

    /// Score U²/V on the base row must not replace the LRT chi-square the
    /// success stamp wrote. `preserve_original_test_fields` copies score
    /// companions only, and only when the Firth row left them empty.
    #[test]
    fn firth_lrt_chi_square_survives_preserve_original_test_fields() {
        let mut base = base_result(RegressionType::ScoreTest);
        base.chi_square = Some(5.0);
        let firth = converged_firth(0.4, 0.1, 6.25);
        let mut row = super::firth_success_result(base, &firth);
        let mut original = base_result(RegressionType::ScoreTest);
        original.chi_square = Some(5.0);
        original.score_statistic = Some(2.0);
        original.score_variance = Some(0.8);
        crate::streaming_runner::preserve_original_test_fields(&mut row, &original);
        assert_eq!(row.chi_square, Some(6.25));
        assert_eq!(row.score_statistic, Some(2.0));
        assert_ne!(row.chi_square, Some(5.0));
    }

    #[test]
    fn firth_failure_result_clears_firth_p_value_and_marks_failed_status() {
        let failed = firth_failure_result(
            base_result(RegressionType::FirthRegression),
            &GwasError::from_kind(GwasErrorKind::FirthFit),
        );
        assert!(failed.p_value.is_nan());
        assert!(
            failed.chi_square.is_none(),
            "chi_square must be None on a NaN headline before finalize_with_fisher_fallback"
        );
        assert!(
            failed.firth_p_value.is_none(),
            "firth_p_value must be None on a failed Firth row, not Some(NaN)"
        );
        assert_eq!(failed.error_details.as_deref(), Some("Firth failed: fit"));
        assert_eq!(failed.error_kind, Some(GwasErrorKind::FirthFit));
        assert_eq!(failed.result_status, ResultStatus::Failed);
    }

    #[test]
    fn firth_failure_result_has_same_shape_across_failure_categories() {
        let fit_failed = firth_failure_result(
            base_result(RegressionType::ScoreTest),
            &GwasError::from_kind(GwasErrorKind::FirthFit),
        );
        let offsets_failed = firth_failure_result(
            base_result(RegressionType::ScoreTest),
            &GwasError::from_kind(GwasErrorKind::FirthMissingOffsets),
        );
        assert!(fit_failed.p_value.is_nan());
        assert!(offsets_failed.p_value.is_nan());
        assert!(fit_failed.chi_square.is_none());
        assert!(offsets_failed.chi_square.is_none());
        assert_eq!(fit_failed.score_p_value, Some(0.02));
        assert_eq!(offsets_failed.score_p_value, Some(0.02));
        assert_eq!(
            fit_failed.error_details.as_deref(),
            Some("Firth failed: fit")
        );
        assert_eq!(
            offsets_failed.error_details.as_deref(),
            Some("Firth failed: missing offsets")
        );
        assert_eq!(fit_failed.error_kind, Some(GwasErrorKind::FirthFit));
        assert_eq!(
            offsets_failed.error_kind,
            Some(GwasErrorKind::FirthMissingOffsets)
        );
    }

    #[test]
    fn firth_failure_result_includes_stable_detail_suffix() {
        let failed = firth_failure_result(
            base_result(RegressionType::ScoreTest),
            &GwasError::new(
                GwasErrorKind::FirthMissingOffsets,
                Some("Null model not precomputed".to_string()),
            ),
        );
        assert_eq!(
            failed.error_details.as_deref(),
            Some("Firth failed: missing offsets (Null model not precomputed)")
        );
    }

    #[test]
    fn firth_failure_result_formats_offset_preparation_detail() {
        let failed = firth_failure_result(
            base_result(RegressionType::FirthRegression),
            &GwasError::new(
                GwasErrorKind::FirthOffsetPreparation,
                Some("non-finite offset at sample 3".to_string()),
            ),
        );
        assert_eq!(
            failed.error_details.as_deref(),
            Some("Firth failed: offset preparation (non-finite offset at sample 3)")
        );
    }

    #[test]
    fn firth_failure_result_formats_fit_detail() {
        let failed = firth_failure_result(
            base_result(RegressionType::FirthRegression),
            &GwasError::new(
                GwasErrorKind::FirthFit,
                Some("no non-zero residualized genotype".to_string()),
            ),
        );
        assert_eq!(
            failed.error_details.as_deref(),
            Some("Firth failed: fit (no non-zero residualized genotype)")
        );
    }

    fn firth_fit(fit_samples: &[usize], offsets: &[f64]) -> crate::entities::FirthNullFit {
        crate::entities::FirthNullFit {
            firth_offset: ndarray::Array1::from(offsets.to_vec()),
            dense_indexing: crate::logistic_null_model_fit::DenseIndexMap::from_dense_indices(
                fit_samples,
            ),
        }
    }

    /// The offsets are read at the projection's samples, in its order,
    /// whatever order or extra samples the fit holds.
    #[test]
    fn firth_null_offsets_follow_the_projection_order() {
        let fit = firth_fit(&[9, 2, 5, 7], &[0.9, 0.2, 0.5, 0.7]);
        let firth = FirthNull::at_samples(&fit, &[5, 9, 2]).expect("every sample has an offset");
        assert_eq!(firth.offsets.to_vec(), [0.5, 0.9, 0.2]);
    }

    /// A projection sample the fit has no finite offset for cannot be fitted.
    #[test]
    fn firth_null_without_a_samples_offset_is_an_error() {
        let fit = firth_fit(&[2, 5], &[0.2, f64::NAN]);
        for (samples, missing) in [(&[2usize, 3][..], 3), (&[2, 5][..], 5), (&[40][..], 40)] {
            let error =
                FirthNull::at_samples(&fit, samples).expect_err("a sample without an offset");
            assert_eq!(
                error,
                format!("Non-finite Firth offset for sample index {missing}")
            );
        }
    }

    /// Each reason maps to the kind its row carries; a missing fit names the
    /// row's chromosome, and an unprepared state keeps the error it was
    /// built with. Without a Firth backend every reason is that.
    #[test]
    fn firth_null_errors_map_to_their_row_kinds() {
        let mut processor =
            crate::vectorized_batch_processor::VectorizedBatchProcessorBuilder::new(
                vec!["s0".to_string()],
                crate::vectorized_batch_processor::VectorizedBatchConfig::default(),
                Arc::new(crate::error_ledger::NoOpGwasRecorder),
                empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
            )
            .build()
            .expect("processor");
        let unprepared = Arc::new(GwasError::new(
            GwasErrorKind::FirthOffsetPreparation,
            Some("no offset".into()),
        ));
        let reasons = || {
            [
                FirthNullError::NotPrecomputed,
                FirthNullError::NotFirth,
                FirthNullError::Unprepared(Arc::clone(&unprepared)),
            ]
        };
        let row_errors = |processor: &VectorizedBatchProcessor| -> Vec<GwasError> {
            reasons()
                .iter()
                .map(|error| (*error.row_error(processor, "p", "pop", "chr2")).clone())
                .collect()
        };
        assert_eq!(
            row_errors(&processor),
            [
                GwasError::new(
                    GwasErrorKind::FirthMissingOffsets,
                    Some(
                        "Null model not precomputed for phenotype 'p' ancestry 'pop' chr 'chr2'"
                            .into()
                    )
                ),
                GwasError::new(
                    GwasErrorKind::FirthMissingOffsets,
                    Some(
                        "Expected Firth null model but found standard logistic model for phenotype 'p' ancestry 'pop' chr 'chr2'"
                            .into()
                    )
                ),
                (*unprepared).clone(),
            ]
        );
        processor.firth_processor = None;
        let unavailable = GwasError::from_kind(GwasErrorKind::FirthProcessorUnavailable);
        assert_eq!(
            row_errors(&processor)[..2],
            [unavailable.clone(), unavailable]
        );
    }

    #[test]
    fn firth_failure_result_does_not_promote_even_when_fe_finite() {
        // Promotion is the emission seam's responsibility. The failure
        // helper must produce a raw NaN row even when fe_p_value is
        // finite. Asserting this keeps the helper narrow and the seam
        // single-source-of-truth for the promote invariant.
        let mut input = base_result(RegressionType::FirthRegression);
        input.fe_p_value = Some(0.013);

        let failed = firth_failure_result(input, &GwasError::from_kind(GwasErrorKind::FirthFit));

        assert!(failed.p_value.is_nan());
        assert_eq!(failed.regression_type, RegressionType::FirthRegression);
        assert_eq!(failed.fe_p_value, Some(0.013));
    }
}

/// Inline Firth rows and forced reprocess of a pair whose projection holds
/// no Firth null state.
#[cfg(test)]
mod firth_null_state_tests {
    use std::sync::Arc;

    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
    use empiroar_core::phenotype::PhenotypeBitmap;
    use empiroar_identity::sample_utils::SampleFilterBuilder;

    use super::FirthNullError;
    use crate::entities::{AssociationResult, GwasErrorKind, NullModel, RegressionType};
    use crate::vectorized_batch_processor::null_model::{
        precompute_null_models, precompute_standard_null_models,
    };
    use crate::vectorized_batch_processor::variant_selection::VariantSelection;
    use crate::vectorized_batch_processor::{
        ComplementScope, VectorizedBatchConfig, VectorizedBatchProcessor,
        VectorizedBatchProcessorBuilder,
    };

    const N: u32 = 120;
    const SET: &str = "all_samples";
    /// The sample the tampered Firth null fit lacks.
    const LACKING: usize = 7;

    fn phenotype() -> PhenotypeBitmap {
        PhenotypeBitmap {
            id: "firth_state_bt".to_string(),
            cases: (0..N).filter(|i| i % 2 == 0).collect(),
            missing: Bitmap::new(),
        }
    }

    /// Carriers are mostly cases, so the score p is below 1 and Firth runs.
    fn variant() -> ETXRoaringGenotype {
        let mut variant = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        (0..N)
            .filter(|i| i % 10 == 0 || i % 15 == 1)
            .for_each(|i| variant.hets.add(i));
        variant
    }

    /// Every score row goes to Firth.
    fn processor() -> VectorizedBatchProcessor {
        let mut config = VectorizedBatchConfig {
            firth_pvalue_threshold: 1.0,
            ..VectorizedBatchConfig::default()
        };
        config.set_min_cell_count_threshold(0);
        config.set_fet_sparse_fallback(0, 0.0);
        VectorizedBatchProcessorBuilder::new(
            (0..N).map(|i| format!("s{i}")).collect(),
            config,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor")
    }

    fn score(processor: &VectorizedBatchProcessor) -> AssociationResult {
        let mut rows = processor
            .process_variants_with_sample_filter(
                &[variant()],
                VariantSelection::all(1),
                &[phenotype()],
                &SampleFilterBuilder::from_sample_count(N),
                SET,
            )
            .expect("binary block");
        assert_eq!(rows.len(), 1);
        rows.pop().unwrap()
    }

    fn reprocess(processor: &VectorizedBatchProcessor) -> AssociationResult {
        reprocess_variant(processor, &variant())
    }

    fn reprocess_variant(
        processor: &VectorizedBatchProcessor,
        variant: &ETXRoaringGenotype,
    ) -> AssociationResult {
        let phenotype = phenotype();
        let target = processor
            .firth_reprocess_target(&phenotype, SET, "chr1")
            .expect("the score pass kept the projection");
        reprocess_on(processor, variant, &target)
    }

    fn reprocess_on(
        processor: &VectorizedBatchProcessor,
        variant: &ETXRoaringGenotype,
        target: &crate::vectorized_batch_processor::FirthReprocessTarget<'_>,
    ) -> AssociationResult {
        processor
            .reprocess_variant_with_firth_within(
                variant,
                target,
                ComplementScope::Master {
                    master_n_samples: N,
                },
            )
            .expect("reprocess row")
    }

    fn firth_key() -> crate::vectorized_batch_processor::CacheKey {
        VectorizedBatchProcessor::null_model_cache_key("firth", &phenotype().id, SET)
    }

    /// The pair's standard fit, stored under its Firth key as well.
    fn store_standard_under_firth_key(processor: &VectorizedBatchProcessor) {
        let fits = &processor.slice_null_fits.models;
        let standard =
            VectorizedBatchProcessor::null_model_cache_key("standard", &phenotype().id, SET);
        let model = Arc::clone(fits.get(&standard).unwrap().value());
        fits.insert(firth_key(), model);
    }

    /// Replaces the pair's Firth null fit with one lacking [`LACKING`], and
    /// returns the original.
    fn drop_sample_from_firth_fit(processor: &VectorizedBatchProcessor) -> Arc<NullModel> {
        drop_sample_from_firth_fit_on(processor, "chr1")
    }

    fn drop_sample_from_firth_fit_on(
        processor: &VectorizedBatchProcessor,
        chromosome: &str,
    ) -> Arc<NullModel> {
        let fits = processor
            .null_fits(chromosome)
            .expect("fits serve the chromosome");
        let original = Arc::clone(fits.models.get(&firth_key()).unwrap().value());
        let NullModel::Firth(fit) = &*original else {
            panic!("a Firth null fit");
        };
        let (masters, offsets): (Vec<usize>, Vec<f64>) = fit
            .dense_indexing
            .iter()
            .filter(|(master, _)| *master != LACKING)
            .map(|(master, dense)| (master, fit.firth_offset[dense]))
            .unzip();
        let lacking = crate::entities::FirthNullFit {
            firth_offset: ndarray::Array1::from(offsets),
            dense_indexing: crate::logistic_null_model_fit::DenseIndexMap::from_dense_indices(
                &masters,
            ),
        };
        fits.models
            .insert(firth_key(), Arc::new(NullModel::Firth(lacking)));
        original
    }

    fn assert_unprepared(row: &AssociationResult, path: &str) {
        assert_eq!(
            row.error_kind,
            Some(GwasErrorKind::FirthOffsetPreparation),
            "{path}: {row:?}"
        );
        assert_eq!(
            row.error_details.as_deref(),
            Some(
                format!(
                    "Firth failed: offset preparation (Non-finite Firth offset for sample index {LACKING})"
                )
                .as_str()
            ),
            "{path}"
        );
        assert!(row.p_value.is_nan(), "{path}: not scored");
        assert!(row.firth_p_value.is_none(), "{path}");
    }

    /// A Firth null fit lacking a projection sample fails the inline Firth
    /// row and the forced reprocess row alike, and the failure is kept with
    /// the projection: restoring the fit does not change the next block.
    #[test]
    fn a_projection_sample_without_a_firth_offset_fails_inline_and_reprocess_rows() {
        let processor = processor();
        precompute_null_models(&processor, &[phenotype()]).expect("null models");
        let original = drop_sample_from_firth_fit(&processor);

        assert_unprepared(&score(&processor), "inline");
        let projection = processor
            .cached_score_projection(&phenotype().id, SET, "chr1")
            .expect("projection");
        assert!(matches!(
            projection.firth_null(),
            Err(FirthNullError::Unprepared(_))
        ));
        assert_unprepared(&reprocess(&processor), "reprocess");

        processor
            .slice_null_fits
            .models
            .insert(firth_key(), original);
        assert_unprepared(&score(&processor), "next block");
    }

    /// Without a Firth null fit and without a recorded precompute failure,
    /// the inline row keeps its score result; a forced reprocess target has
    /// no offsets to fit with.
    #[test]
    fn a_pair_without_a_firth_fit_scores_without_firth_and_reprocesses_as_missing_offsets() {
        let processor = processor();
        precompute_standard_null_models(&processor, &[phenotype()]).expect("standard fits");

        let inline = score(&processor);
        assert!(inline.p_value < 1.0, "the Firth gate opens: {inline:?}");
        assert_eq!(
            inline.regression_type,
            RegressionType::ScoreTest,
            "{inline:?}"
        );
        assert_eq!(inline.error_kind, None);

        let reprocessed = reprocess(&processor);
        assert_eq!(
            reprocessed.error_kind,
            Some(GwasErrorKind::FirthMissingOffsets),
            "{reprocessed:?}"
        );
        assert_eq!(
            reprocessed.error_details.as_deref(),
            Some(
                "Firth failed: missing offsets (Null model not precomputed for phenotype \
                 'firth_state_bt' ancestry 'all_samples' chr 'chr1')"
            )
        );
    }

    /// Without a Firth backend, a projection whose Firth fit lacks a sample
    /// writes `FirthProcessorUnavailable` rows, inline and on reprocess.
    #[test]
    fn a_missing_firth_backend_wins_over_an_unprepared_projection() {
        let mut processor = processor();
        precompute_null_models(&processor, &[phenotype()]).expect("null models");
        drop_sample_from_firth_fit(&processor);
        processor.firth_processor = None;

        for (path, row) in [
            ("inline", score(&processor)),
            ("reprocess", reprocess(&processor)),
        ] {
            assert_eq!(
                row.error_kind,
                Some(GwasErrorKind::FirthProcessorUnavailable),
                "{path}: {row:?}"
            );
            assert!(row.p_value.is_nan(), "{path}");
        }
    }

    /// A standard fit stored under the pair's Firth key leaves the inline
    /// row with its score result and writes a missing-offsets reprocess row
    /// that names the mismatch.
    #[test]
    fn a_standard_fit_under_the_firth_key_reprocesses_as_missing_offsets() {
        let processor = processor();
        precompute_null_models(&processor, &[phenotype()]).expect("null models");
        store_standard_under_firth_key(&processor);

        let inline = score(&processor);
        assert_eq!(
            inline.regression_type,
            RegressionType::ScoreTest,
            "{inline:?}"
        );
        assert_eq!(inline.error_kind, None);
        let reprocessed = reprocess(&processor);
        assert_eq!(
            reprocessed.error_kind,
            Some(GwasErrorKind::FirthMissingOffsets),
            "{reprocessed:?}"
        );
        assert_eq!(
            reprocessed.error_details.as_deref(),
            Some(
                "Firth failed: missing offsets (Expected Firth null model but found standard \
                 logistic model for phenotype 'firth_state_bt' ancestry 'all_samples' chr 'chr1')"
            )
        );
    }

    /// Without LOCO one projection serves every chromosome. A chr2 reprocess
    /// target reads the projection chr1's scoring built, and a pair without
    /// a usable Firth fit names chr2 in its rows, not the chr1 it was built
    /// on: with no Firth fit, and with a standard fit under the Firth key.
    #[test]
    fn without_loco_a_chr2_target_reads_the_chr1_projection_and_names_chr2() {
        let cases = [
            (
                false,
                "Firth failed: missing offsets (Null model not precomputed for phenotype \
                 'firth_state_bt' ancestry 'all_samples' chr 'chr2')",
            ),
            (
                true,
                "Firth failed: missing offsets (Expected Firth null model but found standard \
                 logistic model for phenotype 'firth_state_bt' ancestry 'all_samples' chr 'chr2')",
            ),
        ];
        for (standard_under_firth_key, detail) in cases {
            let processor = processor();
            match standard_under_firth_key {
                true => {
                    precompute_null_models(&processor, &[phenotype()]).expect("null models");
                    store_standard_under_firth_key(&processor);
                }
                false => precompute_standard_null_models(&processor, &[phenotype()])
                    .expect("standard fits"),
            }
            score(&processor);
            let chr1 = processor
                .cached_score_projection(&phenotype().id, SET, "chr1")
                .expect("chr1 projection");

            let phenotype = phenotype();
            let target = processor
                .firth_reprocess_target(&phenotype, SET, "chr2")
                .expect("chr2 target");
            assert!(Arc::ptr_eq(target.projection(), &chr1));
            let mut variant = variant();
            variant.variant_id = "chr2:100:A:G".to_string();
            let row = reprocess_on(&processor, &variant, &target);
            assert_eq!(
                row.error_kind,
                Some(GwasErrorKind::FirthMissingOffsets),
                "{row:?}"
            );
            assert_eq!(row.error_details.as_deref(), Some(detail));
        }
    }

    /// A projection gathers its Firth null state once with Firth fallback
    /// on, however many blocks read it, and never with it off: no Firth null
    /// lookup runs for the pair, and its rows keep their score result.
    #[test]
    fn the_firth_null_gather_runs_once_with_firth_on_and_never_with_it_off() {
        for enabled in [true, false] {
            let mut processor = processor();
            processor.config.enable_firth_fallback = enabled;
            precompute_null_models(&processor, &[phenotype()]).expect("null models");

            let rows = [score(&processor), score(&processor)];
            assert_eq!(
                processor
                    .firth_gathers
                    .load(std::sync::atomic::Ordering::Relaxed),
                usize::from(enabled),
                "enabled={enabled}"
            );
            for row in &rows {
                match enabled {
                    true => assert!(row.firth_p_value.is_some(), "{row:?}"),
                    false => {
                        assert_eq!(row.regression_type, RegressionType::ScoreTest, "{row:?}");
                        assert_eq!(row.error_kind, None);
                    }
                }
            }
        }
    }

    /// A Firth fit that fails on a variant writes one `FirthFit` row with
    /// the fit's error: a monomorphic variant has no carriers to fit.
    #[test]
    fn a_failing_firth_fit_writes_a_firth_fit_row() {
        let processor = processor();
        precompute_null_models(&processor, &[phenotype()]).expect("null models");
        score(&processor);

        let row = reprocess_variant(
            &processor,
            &ETXRoaringGenotype::new("chr1:200:A:G".to_string()),
        );
        assert_eq!(row.error_kind, Some(GwasErrorKind::FirthFit), "{row:?}");
        assert_eq!(
            row.error_details.as_deref(),
            Some("Firth failed: fit (No non-zero genotype values for Firth fit)")
        );
        assert!(row.p_value.is_nan());
    }

    fn loco_processor(chromosomes: &[&str]) -> VectorizedBatchProcessor {
        let ids: Vec<String> = (0..N).map(|i| format!("s{i}")).collect();
        let chromosome_offsets = chromosomes
            .iter()
            .enumerate()
            .map(|(c, chromosome)| {
                let offsets = ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| (id.clone(), 0.05 * (((i + c) % 5) as f64 - 2.0)))
                    .collect();
                ((*chromosome).to_string(), offsets)
            })
            .collect();
        let mut repo = crate::loco_offset_repo::LocoOffsetRepository::new();
        repo.insert_for_test(
            SET.to_string(),
            phenotype().id,
            crate::loco_offset_repo::LocoOffsetData {
                chromosome_offsets,
                sample_ids: ids.clone(),
            },
            &ids,
        );
        let mut config = VectorizedBatchConfig {
            firth_pvalue_threshold: 1.0,
            ..VectorizedBatchConfig::default()
        };
        config.set_min_cell_count_threshold(0);
        config.set_fet_sparse_fallback(0, 0.0);
        VectorizedBatchProcessorBuilder::new(
            ids,
            config,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_loco_offset_repository(Arc::new(repo))
        .build()
        .expect("LOCO processor")
    }

    /// Opens `chromosome`'s scope and fits the pair's null models there, as
    /// the runner does at a boundary.
    fn open_and_fit(processor: &VectorizedBatchProcessor, chromosome: &str) {
        let all: Bitmap = (0..N).collect();
        processor
            .fit_null_models(&[phenotype()], SET, Some(&all), None)
            .expect("planned");
        processor
            .open_chromosome_scope(chromosome, |_, _| true)
            .expect("the scope opens and fits");
    }

    /// Scores the fixture variant in the open `chromosome` scope.
    fn score_in_scope(processor: &VectorizedBatchProcessor, chromosome: &str) -> AssociationResult {
        let mut variant = variant();
        variant.variant_id = format!("{chromosome}:100:A:G");
        let all: Vec<u32> = (0..N).collect();
        let ancestry =
            empiroar_identity::sample_utils::SampleSet::from_indices(&all, SET.to_string());
        let filter = SampleFilterBuilder::from_sample_count(N).with_ancestry_filter(&ancestry);
        let (mut rows, _) = processor
            .process_binary_within(
                &[variant],
                VariantSelection::All { batch_len: 1 },
                &[phenotype()],
                &filter,
                SET,
                ComplementScope::Master {
                    master_n_samples: N,
                },
            )
            .expect("binary block");
        assert_eq!(rows.len(), 1);
        rows.pop().unwrap()
    }

    /// With LOCO each chromosome's scope holds its own null fits and
    /// projection, and so its own Firth null state: a chr1 fit lacking a
    /// sample fails chr1's row only, chr2 gathers fresh state and fits, and
    /// chr1's remembered failure leaves with its scope, so chr1 fits again
    /// once its scope opens again and refits.
    #[test]
    fn with_loco_a_remembered_failure_lives_in_its_chromosomes_scope() {
        let processor = loco_processor(&["chr1", "chr2"]);
        open_and_fit(&processor, "chr1");
        drop_sample_from_firth_fit_on(&processor, "chr1");

        assert_unprepared(&score_in_scope(&processor, "chr1"), "chr1");
        let chr1 = Arc::downgrade(
            &processor
                .cached_score_projection(&phenotype().id, SET, "chr1")
                .expect("chr1 projection"),
        );
        open_and_fit(&processor, "chr2");
        let chr2 = score_in_scope(&processor, "chr2");
        assert!(chr2.firth_p_value.is_some(), "chr2 fits: {chr2:?}");
        assert!(chr1.upgrade().is_none(), "chr1's state left with its scope");

        open_and_fit(&processor, "chr1");
        let chr1_again = score_in_scope(&processor, "chr1");
        assert!(chr1_again.firth_p_value.is_some(), "{chr1_again:?}");
    }
}
