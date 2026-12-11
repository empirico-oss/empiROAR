use super::*;
use crate::entities::ResultStatus;

#[path = "score_path_carrier.rs"]
mod carrier;
#[path = "score_path_projection.rs"]
mod projection;
#[path = "score_path_route.rs"]
mod route;
#[path = "score_path_schedule.rs"]
mod schedule;

#[cfg(test)]
pub(crate) use carrier::compute_carrier_score_with_scratch;
pub(crate) use carrier::{
    compute_score_directly_from_bitmaps, score_insufficient_information_result,
    ScoreComputationOutcome,
};
#[cfg(test)]
pub(crate) use projection::{
    build_nonzero_weight_mask, projection_builds, resolve_logistic_fit, spy_projection_builds,
    take_projection_builds, PhenotypeBundleResolution, ProjectionBuild,
};
pub(crate) use projection::{
    build_phenotype_projection_bundles, FisherOnlyCause, PairScratch, PairValidSets,
    PhenotypeBundle, PhenotypeProjectionBundle,
};
pub(crate) use route::{choose_test_route, run_chosen_test, ScorePreprocessingSplit};
pub(crate) use schedule::{
    process_variants_optimized_with_row_filter_stats, process_variants_optimized_within,
};

pub(super) fn run_score_test_with_null_model_and_projection(
    processor: &VectorizedBatchProcessor,
    variant_scored: &ETXRoaringGenotype,
    flipped: bool,
    pair: &VariantPhenotypePair,
    identity: &VariantIdentity,
    valid_samples: &Bitmap,
    table: BinaryContingencyTable,
    sample_set_id: &str,
    precomputed_projection: &PrecomputedProjection,
    timing_accumulator: &SampleSetTestTimingAccumulator,
    carrier_scratch: &mut super::BinaryRegressionScratch,
) -> Result<AssociationResult, String> {
    let fe_p_value = match processor.config.fe_score_row_mode {
        FeScoreRowMode::Off => None,
        FeScoreRowMode::Always => Some(table.fisher_exact_p_value()),
    };

    let matrix_computation_start = std::time::Instant::now();
    #[cfg(test)]
    if let Some(detail) = processor.take_forced_score_computation_error() {
        return Err(detail);
    }
    let score_outcome = compute_score_directly_from_bitmaps(
        processor,
        variant_scored,
        flipped,
        valid_samples,
        precomputed_projection,
        timing_accumulator,
        carrier_scratch,
    )?;
    let matrix_computation_time = matrix_computation_start.elapsed();
    timing_accumulator.add_score_residualization(matrix_computation_time);

    let (score_u, information) = match score_outcome {
        ScoreComputationOutcome::Computed {
            score_u,
            information,
        } => (score_u, information),
        ScoreComputationOutcome::InsufficientInformation => {
            return Ok(score_insufficient_information_result(
                processor,
                pair,
                identity,
                table,
                sample_set_id,
                fe_p_value,
                flipped,
            ));
        }
    };

    if information.abs() < 1e-10 {
        return Ok(score_insufficient_information_result(
            processor,
            pair,
            identity,
            table,
            sample_set_id,
            fe_p_value,
            flipped,
        ));
    }

    let final_stats_start = std::time::Instant::now();
    // Score beta is U/V on the harmonized tested allele. Do not negate when
    // `flipped`: score_u and information already use recoded g. SPA success
    // later replaces headline beta only.
    let beta = score_u / information;
    let standard_error = 1.0 / information.sqrt();
    let chi_square: f64 = (score_u * score_u) / information;
    let p_value = if chi_square.is_finite() && chi_square >= 0.0 {
        let sqrt_2 = std::f64::consts::SQRT_2;
        let z = chi_square.sqrt();
        (libm::erfc(z / sqrt_2)).max(1e-308)
    } else {
        1.0
    };
    timing_accumulator.add_score_compute(final_stats_start.elapsed());

    let contingency_or = table.odds_ratio();
    Ok(AssociationResult {
        variant_phenotype_pair: pair.clone(),
        sample_set_id: processor.intern(sample_set_id),
        chromosome: Arc::clone(&identity.chrom),
        position: identity.position,
        p_value,
        score_p_value: Some(p_value),
        firth_p_value: None,
        spa_p_value: None,
        fe_p_value,
        error_details: None,
        error_kind: None,
        result_status: ResultStatus::Ok,
        score_beta: Some(beta as f32),
        firth_beta: None,
        score_odds_ratio: Some(beta.exp() as f32),
        firth_odds_ratio: None,
        contingency_odds_ratio: contingency_or,
        beta: Some(beta as f32),
        standard_error: Some(standard_error as f32),
        chi_square: Some(chi_square),
        score_statistic: Some(score_u),
        score_variance: Some(information),
        regression_type: RegressionType::ScoreTest,
        table,
        forced_firth: None,
        forced_firth_attempted: None,
        genotype_recoded: Some(flipped),
        reoriented: false,
        fisher_route: None,
        alleles: identity.alleles.clone(),
    })
}

pub(super) fn run_firth_on_projection(
    processor: &VectorizedBatchProcessor,
    variant_scored: super::firth_path::StoredAltGenotype<'_>,
    phenotype: &PhenotypeBitmap,
    firth: super::firth_path::FirthOnProjection<'_>,
    score_result: AssociationResult,
    timing_accumulator: &SampleSetTestTimingAccumulator,
) -> AssociationResult {
    #[cfg(test)]
    if route::FORCED_FIRTH_FAILURE.with(|slot| slot.take()) {
        // Consume before the fit so an Err arm cannot leave the slot set.
        // Discard the fit; the test asks for FirthNonConvergence either way.
        let _ = super::firth_path::fit_firth_with_canonical_compact_carriers(
            processor,
            variant_scored,
            phenotype,
            firth,
            Some(timing_accumulator),
        );
        return super::firth_path::firth_failure_result(
            score_result,
            &GwasError::from_kind(GwasErrorKind::FirthNonConvergence),
        );
    }
    super::firth_path::fit_firth_row(
        processor,
        variant_scored,
        phenotype,
        firth,
        score_result,
        Some(timing_accumulator),
    )
}
