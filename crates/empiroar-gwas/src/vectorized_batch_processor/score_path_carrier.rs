use super::*;
use crate::entities::ResultStatus;

pub(crate) enum ScoreComputationOutcome {
    Computed { score_u: f64, information: f64 },
    InsufficientInformation,
}

#[inline]
pub(crate) fn score_insufficient_information_result(
    processor: &VectorizedBatchProcessor,
    pair: &VariantPhenotypePair,
    identity: &VariantIdentity,
    table: BinaryContingencyTable,
    sample_set_id: &str,
    fe_p_value: Option<f64>,
    flipped: bool,
) -> AssociationResult {
    let contingency_or = table.odds_ratio();
    AssociationResult {
        variant_phenotype_pair: pair.clone(),
        sample_set_id: processor.intern(sample_set_id),
        chromosome: Arc::clone(&identity.chrom),
        position: identity.position,
        p_value: f64::NAN,
        score_p_value: Some(f64::NAN),
        firth_p_value: None,
        spa_p_value: None,
        fe_p_value,
        error_details: Some(
            GwasError::from_kind(GwasErrorKind::ScoreInsufficientInformation).to_error_details(),
        ),
        error_kind: Some(GwasErrorKind::ScoreInsufficientInformation),
        result_status: ResultStatus::Failed,
        score_beta: None,
        firth_beta: None,
        score_odds_ratio: None,
        firth_odds_ratio: None,
        contingency_odds_ratio: contingency_or,
        beta: None,
        standard_error: None,
        chi_square: None,
        score_statistic: None,
        score_variance: None,
        regression_type: RegressionType::ScoreTest,
        table,
        forced_firth: None,
        forced_firth_attempted: None,
        genotype_recoded: Some(flipped),
        reoriented: false,
        fisher_route: None,
        alleles: identity.alleles.clone(),
    }
}

/// Covariate-adjusted score and information from sums over the
/// nonzero-dosage set (carriers and mean-imputed missing calls):
/// `a = (X'WX)^-1 X'Wg`, `U = g'r - a . X'r`, `V = g'Wg - (X'Wg) . a`.
/// This is the efficient score for `g` with the covariates as nuisance
/// parameters, evaluated without forming the residualized genotype. SAIGE
/// (Zhou et al. 2018) tests binary traits with a covariate-adjusted score
/// statistic of this kind, computed under a logistic mixed model with a
/// variance-ratio adjustment.
pub(crate) fn carrier_score_from_accumulators(
    xtwg: ndarray::ArrayView1<f64>,
    carrier_score: f64,
    carrier_info: f64,
    inv_xtwx: &ndarray::Array2<f64>,
    xtr: &ndarray::Array1<f64>,
) -> (f64, f64, ndarray::Array1<f64>) {
    let a_coeff = inv_xtwx.dot(&xtwg);
    let score_u = carrier_score - a_coeff.dot(xtr);
    let mut xtwg_dot_a = 0.0;
    for (j, &xj) in xtwg.iter().enumerate() {
        xtwg_dot_a += xj * a_coeff[j];
    }
    let information = carrier_info - xtwg_dot_a;
    (score_u, information, a_coeff)
}

/// A called carrier the weight gate dropped makes a mean-imputed missing
/// call the score. The missing bitmap is already the gate's
/// intersection. Clear it when the eligible cohort holds a called carrier
/// the gate does not.
///
/// `gate_is_full` means the weight mask covers the cohort, so the comparison
/// cannot fire and the cohort scan is skipped. The cohort is the comparison
/// set. `projection_samples_bitmap` is built from samples that already
/// cleared the weight floor, so a dropped carrier is absent from both sides
/// of a comparison against it.
fn withhold_imputation_on_a_gutted_carrier_set(
    missing: &mut Bitmap,
    gate_is_full: bool,
    cohort: &Bitmap,
    hets: &Bitmap,
    encoded_homs: &Bitmap,
    called_in_score: u64,
) {
    if gate_is_full {
        return;
    }
    let called_in_cohort = hets.and_cardinality(cohort) + encoded_homs.and_cardinality(cohort);
    if called_in_cohort > called_in_score {
        missing.clear();
    }
}

pub(crate) fn compute_carrier_score_with_scratch(
    variant_scored: &ETXRoaringGenotype,
    flipped: bool,
    valid_samples: &Bitmap,
    projection: &PrecomputedProjection,
    scratch: &mut BinaryRegressionScratch,
    timing_accumulator: &SampleSetTestTimingAccumulator,
) -> (f64, f64, usize, usize, usize, f64, bool) {
    if std::env::var_os("EMPIROAR_SCORE_DEBUG").is_some() {
        eprintln!(
            "[EMPIROAR_SCORE_DEBUG] {} flipped={flipped} n_valid={}",
            variant_scored.variant_id,
            valid_samples.cardinality(),
        );
    }
    scratch.minor_allele_genotype_recoded = flipped;
    let valid_count = valid_samples.cardinality();

    let bitmap_start = std::time::Instant::now();
    scratch.het_bitmap.clone_from(&variant_scored.hets);
    scratch.hom_bitmap.clone_from(&variant_scored.encoded_homs);
    scratch.missing_bitmap.clone_from(&variant_scored.missings);
    // The weight gate drops a called carrier from the score sums. It must
    // also drop mean-imputed missing calls: a mean counted on whoever the
    // gate left writes that survivor's dosage into a missing case, and that
    // case then sets U and V on its own. The table still counts the
    // dropped carriers. A full gate keeps the REGENIE mean-impute. Clearing
    // the bitmap scores the call as dosage 0; the sample stays in the null
    // fit and in `valid_count`.
    scratch.het_bitmap.and_inplace(valid_samples);
    scratch.hom_bitmap.and_inplace(valid_samples);
    scratch.missing_bitmap.and_inplace(valid_samples);
    withhold_imputation_on_a_gutted_carrier_set(
        &mut scratch.missing_bitmap,
        projection.gate_is_full,
        projection.cohort.mask(),
        &variant_scored.hets,
        &variant_scored.encoded_homs,
        scratch.het_bitmap.cardinality() + scratch.hom_bitmap.cardinality(),
    );
    timing_accumulator.add_score_residualization_bitmap_intersections(bitmap_start.elapsed());

    let master_index_mapping_start = std::time::Instant::now();
    timing_accumulator
        .add_score_residualization_master_index_mapping(master_index_mapping_start.elapsed());

    let n_alt_hom = scratch.hom_bitmap.cardinality();
    let n_het = scratch.het_bitmap.cardinality();
    let n_missing = scratch.missing_bitmap.cardinality();
    if crate::vectorized_batch_processor::shared::is_monomorphic_regression_counts(
        n_alt_hom,
        n_het,
        n_missing,
        valid_count,
    ) {
        return (
            0.0,
            0.0,
            n_het as usize,
            n_alt_hom as usize,
            n_missing as usize,
            0.0,
            flipped,
        );
    }
    let mean_genotype =
        crate::vectorized_batch_processor::shared::compute_mean_genotype_from_counts(
            n_alt_hom as f64,
            n_het as f64,
            n_missing as f64,
            valid_count as f64,
        );

    let design = &projection.design;
    let n_covars = design.n_covars();
    scratch.reset_xtwg(n_covars);
    let mut carrier_score = 0.0;
    let mut carrier_info = 0.0;
    let accumulation_start = std::time::Instant::now();
    let xtwg = &mut scratch.xtwg[..n_covars];
    let master_to_projection = design.master_to_projection();
    let covariate_rows = design.rows();
    let weights = projection
        .weights
        .as_slice()
        .expect("weights should be contiguous");
    let residuals = projection
        .residuals
        .as_slice()
        .expect("residuals should be contiguous");

    let het_loop_start = std::time::Instant::now();
    let het_count = VectorizedBatchProcessor::accumulate_bitmap_contribution(
        &scratch.het_bitmap,
        master_to_projection,
        weights,
        residuals,
        covariate_rows,
        n_covars,
        1.0,
        xtwg,
        &mut carrier_score,
        &mut carrier_info,
    );
    timing_accumulator.add_score_residualization_accumulation_het_loop(het_loop_start.elapsed());

    let hom_loop_start = std::time::Instant::now();
    let hom_count = VectorizedBatchProcessor::accumulate_bitmap_contribution(
        &scratch.hom_bitmap,
        master_to_projection,
        weights,
        residuals,
        covariate_rows,
        n_covars,
        2.0,
        xtwg,
        &mut carrier_score,
        &mut carrier_info,
    );
    timing_accumulator.add_score_residualization_accumulation_hom_loop(hom_loop_start.elapsed());

    let missing_loop_start = std::time::Instant::now();
    let missing_count = if n_missing > 0 {
        VectorizedBatchProcessor::accumulate_bitmap_contribution(
            &scratch.missing_bitmap,
            master_to_projection,
            weights,
            residuals,
            covariate_rows,
            n_covars,
            mean_genotype,
            xtwg,
            &mut carrier_score,
            &mut carrier_info,
        )
    } else {
        0
    };
    timing_accumulator
        .add_score_residualization_accumulation_missing_loop(missing_loop_start.elapsed());
    timing_accumulator.add_score_residualization_accumulation(accumulation_start.elapsed());

    let linear_algebra_start = std::time::Instant::now();
    let xtwg_view = ndarray::ArrayView1::from(&scratch.xtwg[..n_covars]);
    let (score_u, information, a_coeff) = carrier_score_from_accumulators(
        xtwg_view,
        carrier_score,
        carrier_info,
        &projection.inv_xtwx,
        &projection.xtr,
    );
    scratch.store_alpha(
        a_coeff
            .as_slice()
            .expect("inv(X'WX) · X'Wg is a fresh contiguous vector"),
    );
    let xtwg_dot_a: f64 = scratch.xtwg[..n_covars]
        .iter()
        .zip(a_coeff.iter())
        .map(|(x, a)| x * a)
        .sum();
    timing_accumulator.add_score_residualization_linear_algebra(linear_algebra_start.elapsed());

    if std::env::var("EMPIROAR_SPA_DEBUG").ok().as_deref() == Some("1") {
        let a_dot_xtr = a_coeff.dot(&projection.xtr);
        eprintln!(
            "[EMPIROAR_SPA_DEBUG] score: carrier_score={carrier_score:.12e} carrier_info={carrier_info:.12e} a·xtr={a_dot_xtr:.12e} xtwg·a={xtwg_dot_a:.12e} score_u={score_u:.12e} info={information:.12e} het={het_count} hom={hom_count}"
        );
        eprintln!(
            "[EMPIROAR_SPA_DEBUG] score: a_coeff={:?} xtr={:?} xtwg={:?}",
            a_coeff.as_slice().unwrap(),
            projection.xtr.as_slice().unwrap(),
            &scratch.xtwg[..n_covars]
        );
    }

    (
        score_u,
        information,
        het_count,
        hom_count,
        missing_count,
        mean_genotype,
        flipped,
    )
}

/// One called carrier is below the weight floor, one survives
/// at a negligible weight, and one case has no genotype. Mean imputation of
/// that case must not become the score.
///
/// The reported rows had every alt allele in controls and a SPA p near
/// 1e-111. This fixture is that pattern at the carrier-score seam.
#[cfg(test)]
mod issue_1133_gated_carrier_score {
    use super::{compute_carrier_score_with_scratch, BinaryRegressionScratch};
    use crate::logistic_null_model_fit::fit_logistic_null;
    use crate::vectorized_batch_processor::score_path::build_nonzero_weight_mask;
    use crate::vectorized_batch_processor::scratch::PrecomputedProjection;
    use crate::vectorized_batch_processor::shared::SampleSetTestTimingAccumulator;
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::VariantOrientation;
    use ndarray::{Array1, Array2};

    const N: usize = 80;
    const N_CASES: u32 = 16;
    /// Control heterozygotes the null pins at mu = 0. The table counts them.
    /// The weight gate drops them.
    const GATED_CARRIERS: [u32; 2] = [N_CASES, N_CASES + 1];
    /// A case with no call. Imputation is the only way it enters the score.
    const MISSING_CASE: u32 = 0;

    #[test]
    fn gated_carriers_do_not_let_an_imputed_missing_case_set_the_score() {
        let mut y = Array1::<f64>::zeros(N);
        for case in 0..N_CASES {
            y[case as usize] = 1.0;
        }
        let mut x = Array2::<f64>::zeros((N, 2));
        for i in 0..N {
            x[[i, 0]] = 1.0;
        }
        for carrier in GATED_CARRIERS {
            x[[carrier as usize, 1]] = 1.0;
        }
        let mut fit = fit_logistic_null(&y, &x, None).expect("null fit");
        // IRLS clamps mu away from 0, so a separated carrier lands just above
        // the 1e-10 floor. Pin one below the floor and leave one at a
        // negligible usable weight, matching the reported one-survivor rows.
        let (dropped, survivor) = (GATED_CARRIERS[0], GATED_CARRIERS[1]);
        fit.residuals[dropped as usize] = 0.0;
        fit.weights[dropped as usize] = 0.0;
        fit.residuals[survivor as usize] = 0.0;
        fit.weights[survivor as usize] = 1e-9;
        assert!(
            fit.weights[dropped as usize].abs() <= 1e-10,
            "the fixture must pin carrier {dropped} below the weight floor"
        );
        assert!(
            (fit.weights[survivor as usize] - 1e-9).abs() < 1e-18,
            "the survivor stays just above the floor"
        );
        assert!(
            fit.weights[MISSING_CASE as usize].abs() > 1e-10,
            "the missing case must survive the weight gate"
        );

        let sample_indices: Vec<usize> = (0..N).collect();
        let mut cases = Bitmap::new();
        for case in 0..N_CASES {
            cases.add(case);
        }
        // for_test inverts X'WX on the weights it is given. Zeroing the
        // carriers makes that column rank-deficient. Production stores the
        // inverse from the fit, then builds the gate from the weights, so
        // invert the usable weights and install the gate afterwards.
        let usable_weights = Array1::from_shape_fn(N, |i| fit.weights[i].max(1e-8));
        let mut projection = PrecomputedProjection::for_test(
            x,
            sample_indices,
            usable_weights,
            fit.residuals.clone(),
            cases.clone(),
        );
        projection.weights = fit.weights.clone();
        projection.inv_xtwx = fit.inv_xt_w_x.clone();
        projection.xtr = projection.design.matrix().t().dot(&fit.residuals);
        projection.nonzero_weight_mask =
            build_nonzero_weight_mask(&(0..N).collect::<Vec<_>>(), fit.weights.as_slice());
        // Production builds this bitmap from samples that already cleared
        // the weight floor. A dropped carrier is absent from it. The cohort
        // still holds that carrier, which is what the withhold compares.
        projection.projection_samples_bitmap = projection.nonzero_weight_mask.clone();
        projection.gate_is_full = false;
        assert!(
            !projection.nonzero_weight_mask.contains(GATED_CARRIERS[0]),
            "build_nonzero_weight_mask must drop the pinned carriers"
        );
        assert!(projection.nonzero_weight_mask.contains(MISSING_CASE));

        let mut hets = Bitmap::new();
        for carrier in GATED_CARRIERS {
            hets.add(carrier);
        }
        let mut missings = Bitmap::new();
        missings.add(MISSING_CASE);
        let variant = ETXRoaringGenotype::from_bitmaps(
            "chr3:71760685:G:A".to_string(),
            hets,
            Bitmap::new(),
            missings,
            VariantOrientation::PROVISIONAL_PLINK,
        );
        // The table's sample set is the cohort minus genotype-missing calls.
        // It still holds both carriers. The score set is the weight gate.
        let table_samples = Bitmap::from_range(0..N as u32);
        assert_eq!(
            variant.hets.and_cardinality(&table_samples),
            GATED_CARRIERS.len() as u64
        );
        assert_eq!(variant.hets.and_cardinality(&cases), 0);

        let timing = SampleSetTestTimingAccumulator::default();
        let mut scratch = BinaryRegressionScratch::default();
        let (score_u, information, het_count, _, missing_count, mean_genotype, _) =
            compute_carrier_score_with_scratch(
                &variant,
                false,
                &projection.nonzero_weight_mask,
                &projection,
                &mut scratch,
                &timing,
            );

        assert_eq!(
            het_count, 1,
            "the surviving called carrier stays in the sums"
        );
        assert_eq!(
            missing_count, 0,
            "a dropped called carrier keeps the missing case out of the score"
        );

        let chi_square = if information > 0.0 {
            score_u * score_u / information
        } else {
            0.0
        };
        let z = chi_square.sqrt();
        assert!(
            z < 1.96,
            "the imputed missing case sets the score. \
             U={score_u:.6e} V={information:.6e} z={z:.4} mean={mean_genotype:.6e}"
        );
    }

    /// A weight gate that keeps every called carrier still mean-imputes.
    /// That is the REGENIE missing-genotype path.
    #[test]
    fn a_full_weight_gate_still_mean_imputes_the_missing_case() {
        let mut y = Array1::<f64>::zeros(N);
        for case in 0..N_CASES {
            y[case as usize] = 1.0;
        }
        let mut x = Array2::<f64>::ones((N, 1));
        for i in 0..N {
            x[[i, 0]] = 1.0;
        }
        let fit = fit_logistic_null(&y, &x, None).expect("null fit");
        assert!(
            fit.weights.iter().all(|w| w.abs() > 1e-10),
            "an intercept-only null must keep every weight usable"
        );
        let mut cases = Bitmap::new();
        for case in 0..N_CASES {
            cases.add(case);
        }
        let projection =
            PrecomputedProjection::for_test(x, (0..N).collect(), fit.weights, fit.residuals, cases);
        let mut hets = Bitmap::new();
        hets.add(N_CASES);
        let mut missings = Bitmap::new();
        missings.add(MISSING_CASE);
        let variant = ETXRoaringGenotype::from_bitmaps(
            "chr3:1:G:A".to_string(),
            hets,
            Bitmap::new(),
            missings,
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let timing = SampleSetTestTimingAccumulator::default();
        let mut scratch = BinaryRegressionScratch::default();
        let (_, _, _, _, missing_count, mean_genotype, _) = compute_carrier_score_with_scratch(
            &variant,
            false,
            &projection.nonzero_weight_mask,
            &projection,
            &mut scratch,
            &timing,
        );
        assert_eq!(missing_count, 1, "a full gate keeps the missing case");
        assert!(
            mean_genotype > 0.0,
            "the missing case is imputed at the called mean, got {mean_genotype}"
        );
    }
}

/// Reference oracle mirroring the production carrier formula on cached projection
/// matrices. Reuses `accumulate_bitmap_contribution` and `carrier_score_from_accumulators`
/// but does not call `compute_carrier_score_with_scratch` (non-circular tests).
#[cfg(test)]
pub(crate) fn reference_carrier_score_dense(
    variant: &ETXRoaringGenotype,
    projection: &PrecomputedProjection,
    _variant_valid: &Bitmap,
    master_n_samples: u32,
) -> (f64, f64) {
    // Oracle intentionally opts into harmonized carrier math via the production builder.
    let mut pair_scratch = crate::vectorized_batch_processor::shared::PairBitmapScratch::default();
    let build = crate::vectorized_batch_processor::shared::build_harmonized_binary_table(
        variant,
        &projection.cohort,
        &projection.phenotype_cases,
        &projection.nonzero_weight_mask,
        projection.gate_is_full,
        empiroar_core::genotype_orientation::HarmonizationCoding::new(
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
            master_n_samples,
        ),
        &RegressionType::ScoreTest,
        &mut pair_scratch,
    )
    .expect("reference oracle requires valid harmonization coding")
    .expect("reference oracle requires a non-empty cohort intersection");
    let variant_scored = build.scored_genotype(variant, &mut pair_scratch);

    let score_samples = &projection.nonzero_weight_mask;
    let valid_count = score_samples.cardinality();

    let mut het_bitmap = variant_scored.hets.clone();
    let mut hom_bitmap = variant_scored.encoded_homs.clone();
    let mut missing_bitmap = variant_scored.missings.clone();
    het_bitmap.and_inplace(score_samples);
    hom_bitmap.and_inplace(score_samples);
    missing_bitmap.and_inplace(score_samples);
    withhold_imputation_on_a_gutted_carrier_set(
        &mut missing_bitmap,
        projection.gate_is_full,
        projection.cohort.mask(),
        &variant_scored.hets,
        &variant_scored.encoded_homs,
        het_bitmap.cardinality() + hom_bitmap.cardinality(),
    );

    let n_alt_hom = hom_bitmap.cardinality();
    let n_het = het_bitmap.cardinality();
    let n_missing = missing_bitmap.cardinality();
    if crate::vectorized_batch_processor::shared::is_monomorphic_regression_counts(
        n_alt_hom,
        n_het,
        n_missing,
        valid_count,
    ) {
        return (0.0, 0.0);
    }
    let mean_genotype =
        crate::vectorized_batch_processor::shared::compute_mean_genotype_from_counts(
            n_alt_hom as f64,
            n_het as f64,
            n_missing as f64,
            valid_count as f64,
        );

    let n_covars = projection.design.n_covars();
    let mut xtwg = vec![0.0f64; n_covars];
    let mut carrier_score = 0.0;
    let mut carrier_info = 0.0;
    let master_to_projection = projection.design.master_to_projection();
    let covariate_rows = projection.design.rows();
    let weights = projection
        .weights
        .as_slice()
        .expect("weights should be contiguous");
    let residuals = projection
        .residuals
        .as_slice()
        .expect("residuals should be contiguous");

    VectorizedBatchProcessor::accumulate_bitmap_contribution(
        &het_bitmap,
        master_to_projection,
        weights,
        residuals,
        covariate_rows,
        n_covars,
        1.0,
        &mut xtwg,
        &mut carrier_score,
        &mut carrier_info,
    );
    VectorizedBatchProcessor::accumulate_bitmap_contribution(
        &hom_bitmap,
        master_to_projection,
        weights,
        residuals,
        covariate_rows,
        n_covars,
        2.0,
        &mut xtwg,
        &mut carrier_score,
        &mut carrier_info,
    );
    if n_missing > 0 {
        VectorizedBatchProcessor::accumulate_bitmap_contribution(
            &missing_bitmap,
            master_to_projection,
            weights,
            residuals,
            covariate_rows,
            n_covars,
            mean_genotype,
            &mut xtwg,
            &mut carrier_score,
            &mut carrier_info,
        );
    }

    let (score_u, information, _) = carrier_score_from_accumulators(
        ndarray::ArrayView1::from(&xtwg),
        carrier_score,
        carrier_info,
        &projection.inv_xtwx,
        &projection.xtr,
    );
    (score_u, information)
}

pub(crate) fn compute_score_directly_from_bitmaps(
    processor: &VectorizedBatchProcessor,
    variant_scored: &ETXRoaringGenotype,
    flipped: bool,
    valid_samples: &Bitmap,
    projection: &PrecomputedProjection,
    timing_accumulator: &SampleSetTestTimingAccumulator,
    carrier_scratch: &mut crate::vectorized_batch_processor::BinaryRegressionScratch,
) -> Result<ScoreComputationOutcome, String> {
    let total_start = std::time::Instant::now();

    if processor.covariate_matrix.is_some() {
        let carrier_start = std::time::Instant::now();
        let (score_u, information, het_count, hom_count, missing_count, mean_genotype, _flipped) =
            compute_carrier_score_with_scratch(
                variant_scored,
                flipped,
                valid_samples,
                projection,
                carrier_scratch,
                timing_accumulator,
            );

        if information.abs() < 1e-10 {
            return Ok(ScoreComputationOutcome::InsufficientInformation);
        }

        let total_time = total_start.elapsed();
        let carrier_time = carrier_start.elapsed();
        if total_time.as_millis() > 20 {
            debug!(
                "SCORE CARRIER-FIRST: total={:.2?}, carrier={:.2?}, n={} c_het={} c_hom={} c_miss={} g_miss={:.3e}",
                total_time,
                carrier_time,
                projection.n_samples,
                het_count,
                hom_count,
                missing_count,
                mean_genotype
            );
        }

        Ok(ScoreComputationOutcome::Computed {
            score_u,
            information,
        })
    } else {
        let mut sum_w = 0.0;
        let mut sum_wg = 0.0;
        let mut score_u = 0.0;
        let mut information = 0.0;
        let valid_count = valid_samples.cardinality();
        carrier_scratch.minor_allele_genotype_recoded = flipped;
        let bitmap_start = std::time::Instant::now();
        let alt_hom_valid = &variant_scored.encoded_homs & valid_samples;
        let het_valid = &variant_scored.hets & valid_samples;
        let mut missing_valid = &variant_scored.missings & valid_samples;
        withhold_imputation_on_a_gutted_carrier_set(
            &mut missing_valid,
            projection.gate_is_full,
            projection.cohort.mask(),
            &variant_scored.hets,
            &variant_scored.encoded_homs,
            alt_hom_valid.cardinality() + het_valid.cardinality(),
        );
        let n_alt_hom = alt_hom_valid.cardinality();
        let n_het = het_valid.cardinality();
        let n_missing = missing_valid.cardinality();
        if crate::vectorized_batch_processor::shared::is_monomorphic_regression_counts(
            n_alt_hom,
            n_het,
            n_missing,
            valid_count,
        ) {
            return Ok(ScoreComputationOutcome::InsufficientInformation);
        }
        let mean_genotype =
            crate::vectorized_batch_processor::shared::compute_mean_genotype_from_counts(
                n_alt_hom as f64,
                n_het as f64,
                n_missing as f64,
                valid_count as f64,
            );
        timing_accumulator.add_score_residualization_bitmap_intersections(bitmap_start.elapsed());

        let master_index_mapping_start = std::time::Instant::now();
        let master_to_projection = projection.design.master_to_projection();
        let intercept_pass1_start = std::time::Instant::now();
        for sample_idx_u32 in valid_samples.iter() {
            let master_idx = sample_idx_u32 as usize;
            if master_idx >= master_to_projection.len() {
                continue;
            }
            let filtered_pos = master_to_projection[master_idx];
            if filtered_pos == NOT_IN_PROJECTION {
                continue;
            }
            let filtered_pos = filtered_pos as usize;
            if filtered_pos >= projection.weights.len()
                || filtered_pos >= projection.residuals.len()
            {
                continue;
            }

            let w = projection.weights[filtered_pos];
            if w <= 1e-10 {
                continue;
            }

            let g = crate::vectorized_batch_processor::shared::resolve_genotype_from_bitmaps(
                &alt_hom_valid,
                &het_valid,
                &missing_valid,
                sample_idx_u32,
                mean_genotype,
            );

            sum_w += w;
            sum_wg += w * g;
        }
        timing_accumulator.add_score_residualization_accumulation_intercept_pass1(
            intercept_pass1_start.elapsed(),
        );
        timing_accumulator
            .add_score_residualization_master_index_mapping(master_index_mapping_start.elapsed());

        let weighted_mean_g = if sum_w > 0.0 { sum_wg / sum_w } else { 0.0 };

        let accumulation_start = std::time::Instant::now();
        let intercept_pass2_start = std::time::Instant::now();
        for sample_idx_u32 in valid_samples.iter() {
            let master_idx = sample_idx_u32 as usize;
            if master_idx >= master_to_projection.len() {
                continue;
            }
            let filtered_pos = master_to_projection[master_idx];
            if filtered_pos == NOT_IN_PROJECTION {
                continue;
            }
            let filtered_pos = filtered_pos as usize;
            if filtered_pos >= projection.weights.len()
                || filtered_pos >= projection.residuals.len()
            {
                continue;
            }

            let w = projection.weights[filtered_pos];
            if w <= 1e-10 {
                continue;
            }

            let g = crate::vectorized_batch_processor::shared::resolve_genotype_from_bitmaps(
                &alt_hom_valid,
                &het_valid,
                &missing_valid,
                sample_idx_u32,
                mean_genotype,
            );

            let gres = g - weighted_mean_g;
            let residual = projection.residuals[filtered_pos];

            score_u += gres * residual;
            information += w * gres * gres;
        }
        timing_accumulator.add_score_residualization_accumulation_intercept_pass2(
            intercept_pass2_start.elapsed(),
        );
        timing_accumulator.add_score_residualization_accumulation(accumulation_start.elapsed());

        Ok(ScoreComputationOutcome::Computed {
            score_u,
            information,
        })
    }
}

#[cfg(test)]
mod minor_allele_recode_score_tests {
    use super::compute_carrier_score_with_scratch;
    use super::{BinaryRegressionScratch, PrecomputedProjection};
    use crate::eligible_cohort::PhenotypeEligibleCohort;
    use crate::vectorized_batch_processor::shared::recode_variant_to_minor_allele_genotype;
    use crate::vectorized_batch_processor::shared::SampleSetTestTimingAccumulator;
    use crate::vectorized_batch_processor::ProjectionDesign;
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::VariantOrientation;
    use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, HarmonizationCoding};
    use ndarray::{Array1, Array2};

    fn bitmap_from(indices: &[u32]) -> Bitmap {
        let mut bm = Bitmap::new();
        for &idx in indices {
            bm.add(idx);
        }
        bm
    }

    fn alt_major_variant() -> ETXRoaringGenotype {
        ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            bitmap_from(&[4]),
            bitmap_from(&[0, 1, 2, 3]),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        )
    }

    fn make_projection_5samples() -> PrecomputedProjection {
        let n = 5usize;
        let projection_bitmap = Bitmap::from_range(0..n as u32);
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let gate_is_full = cohort.nonzero_weight_gate_is_full(&projection_bitmap);
        let weights = Array1::from_elem(n, 1.0);
        let residuals = Array1::from_elem(n, 0.1);
        let x_filtered = Array2::from_elem((n, 1), 1.0);
        let inv_xtwx = Array2::from_shape_vec((1, 1), vec![1.0 / n as f64]).unwrap();
        let xtr = Array1::from_elem(1, 0.5);
        PrecomputedProjection {
            design: ProjectionDesign::for_test(x_filtered, (0..n).collect()),
            residuals,
            weights,
            inv_xtwx,
            xtr,
            n_samples: n,
            projection_samples_bitmap: projection_bitmap.clone(),
            nonzero_weight_mask: projection_bitmap,
            gate_is_full,
            cohort,
            phenotype_cases: Bitmap::new(),
            firth: Err(
                crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed,
            ),
            harmonization_coding: HarmonizationCoding::new(
                DatasetGenotypeCoding::STANDARD,
                n as u32,
            ),
        }
    }

    #[test]
    fn compute_carrier_score_flip_path_matches_manual_recode() {
        let projection = make_projection_5samples();
        let valid_samples = Bitmap::from_range(0..5);
        let timing = SampleSetTestTimingAccumulator::default();

        let variant = alt_major_variant();
        let recoded = recode_variant_to_minor_allele_genotype(&variant, 5);
        let mut scratch_flip = BinaryRegressionScratch {
            minor_allele_genotype_recoded: false,
            ..BinaryRegressionScratch::default()
        };
        let flip_out = compute_carrier_score_with_scratch(
            &recoded,
            true,
            &valid_samples,
            &projection,
            &mut scratch_flip,
            &timing,
        );
        assert!(scratch_flip.minor_allele_genotype_recoded);

        let mut scratch_borrowed = BinaryRegressionScratch {
            minor_allele_genotype_recoded: false,
            ..BinaryRegressionScratch::default()
        };
        let borrowed_out = compute_carrier_score_with_scratch(
            &recoded,
            true,
            &valid_samples,
            &projection,
            &mut scratch_borrowed,
            &timing,
        );
        assert!(scratch_borrowed.minor_allele_genotype_recoded);

        assert_eq!(flip_out.0, borrowed_out.0);
        assert_eq!(flip_out.1, borrowed_out.1);
        assert_eq!(flip_out.2, borrowed_out.2);
        assert_eq!(flip_out.3, borrowed_out.3);
        assert_eq!(flip_out.4, borrowed_out.4);
        assert!((flip_out.5 - borrowed_out.5).abs() < 1e-12);
        assert!(flip_out.6);
        assert!(borrowed_out.6);
    }
}

#[cfg(test)]
mod scratch_reuse_tests {
    use super::compute_carrier_score_with_scratch;
    use super::{BinaryRegressionScratch, PrecomputedProjection};
    use crate::vectorized_batch_processor::assert_reused_scratch_matches_fresh;
    use crate::vectorized_batch_processor::shared::SampleSetTestTimingAccumulator;
    use crate::vectorized_batch_processor::spa_path::run_spa_correction;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;

    /// `(score, information)` of `variant` on `scratch`. The fixture's
    /// `(X'WX)^{-1}` is exact, so the information is positive.
    fn score(
        projection: &PrecomputedProjection,
        variant: &ETXRoaringGenotype,
        scratch: &mut BinaryRegressionScratch,
    ) -> (f64, f64) {
        let (score_u, information, ..) = compute_carrier_score_with_scratch(
            variant,
            false,
            &projection.nonzero_weight_mask,
            projection,
            scratch,
            &SampleSetTestTimingAccumulator::default(),
        );
        assert!(information > 0.0, "information {information}");
        (score_u, information)
    }

    /// A worker's scratch outlives the design it last scored. Scoring a
    /// design of another covariate count, cohort size or weight gate on it
    /// matches a fresh scratch.
    #[test]
    fn a_reused_scratch_scores_like_a_fresh_one_across_design_shapes() {
        assert_reused_scratch_matches_fresh(score);
    }

    /// SPA reads the score's `alpha` and carrier bitmaps from the same
    /// scratch and refills its own per-sample and per-carrier buffers.
    #[test]
    fn a_reused_scratch_corrects_spa_like_a_fresh_one_across_design_shapes() {
        assert_reused_scratch_matches_fresh(
            |projection, variant, scratch: &mut BinaryRegressionScratch| {
                let (score_u, information) = score(projection, variant, scratch);
                let spa = run_spa_correction(
                    scratch,
                    &projection.nonzero_weight_mask,
                    projection,
                    score_u,
                    information,
                )
                .map_err(|failure| format!("{failure:?}"));
                assert!(spa.is_ok(), "{spa:?}");
                spa
            },
        );
    }
}

#[cfg(test)]
mod intercept_score_index_tests {
    use super::compute_score_directly_from_bitmaps;
    use super::{BinaryRegressionScratch, PrecomputedProjection};
    use crate::eligible_cohort::PhenotypeEligibleCohort;
    use crate::logistic_null_model_fit::{DenseIndexMap, LogisticNullFit};
    use crate::vectorized_batch_processor::shared::SampleSetTestTimingAccumulator;
    use crate::vectorized_batch_processor::ProjectionDesign;
    use crate::vectorized_batch_processor::{
        VectorizedBatchConfig, VectorizedBatchProcessorBuilder,
    };
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, HarmonizationCoding};
    use ndarray::{Array1, Array2};

    /// Intercept score must index `projection.weights` / `projection.residuals`
    /// with the filtered position. A later kept sample whose filtered position
    /// exceeds `null_fit.weights.len()` must not panic; its residual must still
    /// enter the score.
    #[test]
    fn intercept_score_uses_filtered_position_past_null_fit_len() {
        let projection_bitmap = Bitmap::of(&[0, 2]);
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let projection = PrecomputedProjection {
            design: ProjectionDesign::for_test(Array2::ones((2, 1)), vec![0, 2]),
            residuals: Array1::from_vec(vec![0.2, 0.5]),
            weights: Array1::from_vec(vec![0.25, 0.25]),
            inv_xtwx: Array2::eye(1),
            xtr: Array1::zeros(1),
            n_samples: 2,
            projection_samples_bitmap: projection_bitmap.clone(),
            nonzero_weight_mask: projection_bitmap,
            gate_is_full: true,
            cohort,
            phenotype_cases: Bitmap::new(),
            // Filtered positions 0 and 1. Position 1 is past null_fit.weights.len().
            firth: Err(
                crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed,
            ),
            harmonization_coding: HarmonizationCoding::new(DatasetGenotypeCoding::STANDARD, 3),
        };
        let null_fit = LogisticNullFit {
            residuals: Array1::from_vec(vec![9.0]),
            weights: Array1::from_vec(vec![0.25]),
            inv_xt_w_x: Array2::eye(1),
            dense_indexing: DenseIndexMap::identity(1),
            diagnostics: Default::default(),
            kept_columns: None,
        };
        assert!(
            projection.design.master_to_projection()[2] as usize >= null_fit.weights.len(),
            "fixture must place the later sample past the null-fit vector"
        );

        let processor = VectorizedBatchProcessorBuilder::new(
            vec!["s0".to_string(), "s1".to_string(), "s2".to_string()],
            VectorizedBatchConfig::default(),
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor");
        let mut variant = ETXRoaringGenotype::new("chr1:1:A:G".to_string());
        variant.hets.add(2);
        let timing = SampleSetTestTimingAccumulator::default();
        let mut scratch = BinaryRegressionScratch::default();
        let outcome = compute_score_directly_from_bitmaps(
            &processor,
            &variant,
            false,
            &Bitmap::of(&[0, 2]),
            &projection,
            &timing,
            &mut scratch,
        )
        .expect("intercept score");

        let super::ScoreComputationOutcome::Computed {
            score_u,
            information,
        } = outcome
        else {
            panic!("later kept sample must leave a computed score, not insufficient information");
        };
        // g = {0, 1}, w = 0.25. Weighted mean is 0.5. Residuals are the
        // projection values, not null_fit.residuals[1] (which does not exist).
        assert!(
            (score_u - 0.15).abs() < 1e-12,
            "later sample residual must enter the score, got {score_u}"
        );
        assert!(
            (information - 0.125).abs() < 1e-12,
            "information {information}"
        );
    }

    /// The no-covariate branch mean-imputes only when the weight gate keeps
    /// every called carrier. A dropped carrier scores the missing call at
    /// dosage 0. A surviving hom keeps two genotype classes either way, so
    /// dosage 0 and the called mean disagree on `score_u`.
    #[test]
    fn intercept_only_gutted_gate_does_not_impute_the_missing_case() {
        // Cohort {0, 1, 2, 3}. Gate drops the called het at 1 and keeps the
        // missing case at 0, a reference call at 2, and the surviving hom
        // at 3. The reference call keeps two genotype classes after the
        // missing bitmap is cleared and after it is mean-imputed.
        let cohort_mask = Bitmap::from_range(0..4);
        let gate = Bitmap::of(&[0, 2, 3]);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask, None, |_, _| {});
        let projection = PrecomputedProjection {
            design: ProjectionDesign::for_test(Array2::ones((3, 1)), vec![0, 2, 3]),
            residuals: Array1::from_vec(vec![0.8, 0.0, 0.0]),
            weights: Array1::from_vec(vec![0.25, 0.25, 0.25]),
            inv_xtwx: Array2::eye(1),
            xtr: Array1::zeros(1),
            n_samples: 3,
            projection_samples_bitmap: gate.clone(),
            nonzero_weight_mask: gate.clone(),
            gate_is_full: false,
            cohort,
            phenotype_cases: Bitmap::of(&[0]),
            firth: Err(
                crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed,
            ),
            harmonization_coding: HarmonizationCoding::new(DatasetGenotypeCoding::STANDARD, 4),
        };
        let processor = VectorizedBatchProcessorBuilder::new(
            vec![
                "s0".to_string(),
                "s1".to_string(),
                "s2".to_string(),
                "s3".to_string(),
            ],
            VectorizedBatchConfig::default(),
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor");
        let mut variant = ETXRoaringGenotype::new("chr3:71760685:G:A".to_string());
        variant.encoded_homs.add(3);
        variant.hets.add(1);
        variant.missings.add(0);
        let timing = SampleSetTestTimingAccumulator::default();
        let mut scratch = BinaryRegressionScratch::default();
        let outcome = compute_score_directly_from_bitmaps(
            &processor,
            &variant,
            false,
            &gate,
            &projection,
            &timing,
            &mut scratch,
        )
        .expect("intercept score");
        let super::ScoreComputationOutcome::Computed { score_u, .. } = outcome else {
            panic!("the surviving hom must leave a computed score");
        };
        // Dosage 0: gate genotypes are 0, 0, 2. The intercept score centers g
        // and does not multiply by weight. The called mean is 2/3, so the
        // missing case contributes (0 - 2/3) * 0.8. A no-op helper
        // mean-imputes sample 0 at 2/2 = 1, and that term is
        // (1 - 1) * 0.8 = 0. Both shapes have a reference call and a hom.
        let dosage_zero =
            (0.0 - 2.0 / 3.0) * 0.8 + (0.0 - 2.0 / 3.0) * 0.0 + (2.0 - 2.0 / 3.0) * 0.0;
        assert!(
            (score_u - dosage_zero).abs() < 1e-12,
            "missing case at dosage 0 must move the score, got {score_u}, expected {dosage_zero}"
        );
    }

    /// A filtered position inside `weights` but past `residuals` must not
    /// panic, and that sample must not contribute a residual that does not
    /// exist. Only the in-range residual (0.2 at filtered position 0) may
    /// enter the score.
    #[test]
    fn intercept_score_skips_filtered_position_past_residuals_len() {
        let projection_bitmap = Bitmap::of(&[0, 2]);
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let projection = PrecomputedProjection {
            design: ProjectionDesign::for_test(Array2::ones((2, 1)), vec![0, 2]),
            residuals: Array1::from_vec(vec![0.2]),
            weights: Array1::from_vec(vec![0.25, 0.25]),
            inv_xtwx: Array2::eye(1),
            xtr: Array1::zeros(1),
            n_samples: 2,
            projection_samples_bitmap: projection_bitmap.clone(),
            nonzero_weight_mask: projection_bitmap,
            gate_is_full: true,
            cohort,
            phenotype_cases: Bitmap::new(),
            // Sample 2 maps to filtered position 1: in weights, past residuals.
            firth: Err(
                crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed,
            ),
            harmonization_coding: HarmonizationCoding::new(DatasetGenotypeCoding::STANDARD, 3),
        };
        assert!(
            (projection.design.master_to_projection()[2] as usize) < projection.weights.len(),
            "fixture must place the scored sample inside the weight vector"
        );
        assert!(
            projection.design.master_to_projection()[2] as usize >= projection.residuals.len(),
            "fixture must place the scored sample past the residual vector"
        );

        let processor = VectorizedBatchProcessorBuilder::new(
            vec!["s0".to_string(), "s1".to_string(), "s2".to_string()],
            VectorizedBatchConfig::default(),
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor");
        let mut variant = ETXRoaringGenotype::new("chr1:1:A:G".to_string());
        variant.hets.add(2);
        let timing = SampleSetTestTimingAccumulator::default();
        let mut scratch = BinaryRegressionScratch::default();
        let outcome = compute_score_directly_from_bitmaps(
            &processor,
            &variant,
            false,
            &Bitmap::of(&[0, 2]),
            &projection,
            &timing,
            &mut scratch,
        )
        .expect("intercept score must not panic on a short residual vector");

        match outcome {
            super::ScoreComputationOutcome::InsufficientInformation => {}
            super::ScoreComputationOutcome::Computed {
                score_u,
                information,
            } => {
                // Sample 0 only: g = 0, w = 0.25, residual = 0.2. The out-of-range
                // sample is skipped, so the weighted mean is 0 and its residual
                // never enters. Including it would yield score_u = 0.15.
                assert!(
                    (score_u - 0.0).abs() < 1e-12,
                    "out-of-range residual must not enter the score, got {score_u}"
                );
                assert!(
                    (information - 0.0).abs() < 1e-12,
                    "out-of-range sample must not enter information, got {information}"
                );
            }
        }
    }
}

#[cfg(test)]
mod reference_oracle_tests {
    use super::{compute_carrier_score_with_scratch, reference_carrier_score_dense};
    use super::{BinaryRegressionScratch, PrecomputedProjection};
    use crate::eligible_cohort::PhenotypeEligibleCohort;
    use crate::vectorized_batch_processor::shared::SampleSetTestTimingAccumulator;
    use crate::vectorized_batch_processor::ProjectionDesign;
    use crate::RegressionType;
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, HarmonizationCoding};
    use ndarray::{Array1, Array2};

    fn variant_with_missing(n: u32) -> ETXRoaringGenotype {
        let mut variant = ETXRoaringGenotype::new("chr1:1:A:G".to_string());
        for i in 0..3 {
            variant.encoded_homs.add(i);
        }
        for i in 3..6 {
            variant.hets.add(i);
        }
        for i in 6..9 {
            variant.missings.add(i);
        }
        let _ = n;
        variant
    }

    fn make_projection_n(n: usize) -> PrecomputedProjection {
        let projection_bitmap = Bitmap::from_range(0..n as u32);
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let gate_is_full = cohort.nonzero_weight_gate_is_full(&projection_bitmap);
        PrecomputedProjection {
            design: ProjectionDesign::for_test(Array2::from_elem((n, 1), 1.0), (0..n).collect()),
            residuals: Array1::from_elem(n, 0.1),
            weights: Array1::from_elem(n, 1.0),
            inv_xtwx: Array2::from_shape_vec((1, 1), vec![1.0 / n as f64]).unwrap(),
            xtr: Array1::from_elem(1, 0.5),
            n_samples: n,
            projection_samples_bitmap: projection_bitmap.clone(),
            nonzero_weight_mask: projection_bitmap,
            gate_is_full,
            cohort,
            phenotype_cases: Bitmap::new(),
            firth: Err(
                crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed,
            ),
            harmonization_coding: HarmonizationCoding::new(
                DatasetGenotypeCoding::STANDARD,
                n as u32,
            ),
        }
    }

    fn assert_dense_matches_bitmap() {
        let n = 10usize;
        let variant = variant_with_missing(n as u32);
        let mut variant_valid = Bitmap::new();
        for i in 0..n as u32 {
            if !variant.missings.contains(i) {
                variant_valid.add(i);
            }
        }
        let projection = make_projection_n(n);
        let mut pair_scratch =
            crate::vectorized_batch_processor::shared::PairBitmapScratch::default();
        let build = crate::vectorized_batch_processor::shared::build_harmonized_binary_table(
            &variant,
            &projection.cohort,
            &projection.phenotype_cases,
            &projection.nonzero_weight_mask,
            projection.gate_is_full,
            empiroar_core::genotype_orientation::HarmonizationCoding::new(
                empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
                n as u32,
            ),
            &RegressionType::ScoreTest,
            &mut pair_scratch,
        )
        .expect("valid harmonization coding")
        .expect("reference oracle cohort intersection");
        let flipped = build.flipped;
        let variant_scored = build.scored_genotype(&variant, &mut pair_scratch);
        let score_samples = &projection.nonzero_weight_mask;

        let timing = SampleSetTestTimingAccumulator::default();
        let mut scratch = BinaryRegressionScratch::default();
        let (score_bitmap, info_bitmap, _, _, _, _, _) = compute_carrier_score_with_scratch(
            &variant_scored,
            flipped,
            score_samples,
            &projection,
            &mut scratch,
            &timing,
        );
        let (score_dense, info_dense) =
            reference_carrier_score_dense(&variant, &projection, &variant_valid, n as u32);

        assert!(
            (score_bitmap - score_dense).abs() < 1e-9,
            "score mismatch: bitmap={score_bitmap:.12e} dense={score_dense:.12e}"
        );
        assert!(
            (info_bitmap - info_dense).abs() < 1e-9,
            "info mismatch: bitmap={info_bitmap:.12e} dense={info_dense:.12e}"
        );
    }

    #[test]
    fn reference_carrier_score_dense_matches_bitmap_path() {
        assert_dense_matches_bitmap();
    }
}

#[cfg(test)]
mod harmonization_builder_tests {
    use super::{compute_carrier_score_with_scratch, score_insufficient_information_result};
    use super::{BinaryRegressionScratch, PrecomputedProjection};
    use crate::eligible_cohort::PhenotypeEligibleCohort;
    use crate::entities::{RegressionType, VariantPhenotypePair};
    use crate::vectorized_batch_processor::shared::SampleSetTestTimingAccumulator;
    use crate::vectorized_batch_processor::shared::{
        build_harmonized_binary_table, HarmonizedGenotypeSlot, HarmonizedPairTableBuild,
        PairBitmapScratch,
    };
    use crate::vectorized_batch_processor::ProjectionDesign;
    use crate::vectorized_batch_processor::{
        VectorizedBatchConfig, VectorizedBatchProcessorBuilder,
    };
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, HarmonizationCoding};
    use ndarray::{Array1, Array2};
    use std::sync::Arc;

    fn harmonization_coding(
        minor_allele_encoded: bool,
        master_n_samples: u32,
    ) -> HarmonizationCoding {
        HarmonizationCoding::new(
            DatasetGenotypeCoding::from_metadata(minor_allele_encoded),
            master_n_samples,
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

    #[test]
    fn harmonization_flip_uses_weight_gated_valid_samples_not_regression_universe() {
        let nonzero = Bitmap::from_range(0..10);
        let projection_bitmap = nonzero.clone();
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let mut variant = ETXRoaringGenotype::new("chr1:1:A:G".to_string());
        for i in 0..8 {
            variant.encoded_homs.add(i);
        }
        for i in 8..10 {
            variant.missings.add(i);
        }
        let projection = PrecomputedProjection {
            design: ProjectionDesign::for_test(Array2::from_elem((10, 1), 1.0), (0..10).collect()),
            residuals: Array1::from_elem(10, 0.1),
            weights: Array1::from_elem(10, 1.0),
            inv_xtwx: Array2::from_shape_vec((1, 1), vec![0.1]).unwrap(),
            xtr: Array1::from_elem(1, 0.5),
            n_samples: 10,
            projection_samples_bitmap: projection_bitmap,
            nonzero_weight_mask: nonzero,
            gate_is_full: cohort.nonzero_weight_gate_is_full(&Bitmap::from_range(0..10)),
            cohort,
            phenotype_cases: Bitmap::new(),
            firth: Err(
                crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed,
            ),
            harmonization_coding: harmonization_coding(false, 10),
        };
        let mut scratch = PairBitmapScratch::default();
        let _build = expect_harmonized_binary(
            &variant,
            &projection.cohort,
            &projection.phenotype_cases,
            &projection.nonzero_weight_mask,
            projection.gate_is_full,
            harmonization_coding(false, 10),
            &RegressionType::ScoreTest,
            &mut scratch,
        );
        assert_ne!(
            projection.nonzero_weight_mask.to_vec(),
            scratch.valid_samples.to_vec(),
            "harmonization mask must be weight-gated variant-valid samples, not the regression universe"
        );
    }

    fn make_projection_n(n: usize) -> PrecomputedProjection {
        let projection_bitmap = Bitmap::from_range(0..n as u32);
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let gate_is_full = cohort.nonzero_weight_gate_is_full(&projection_bitmap);
        PrecomputedProjection {
            design: ProjectionDesign::for_test(Array2::from_elem((n, 1), 1.0), (0..n).collect()),
            residuals: Array1::from_elem(n, 0.1),
            weights: Array1::from_elem(n, 1.0),
            inv_xtwx: Array2::from_shape_vec((1, 1), vec![1.0 / n as f64]).unwrap(),
            xtr: Array1::from_elem(1, 0.5),
            n_samples: n,
            projection_samples_bitmap: projection_bitmap.clone(),
            nonzero_weight_mask: projection_bitmap,
            gate_is_full,
            cohort,
            phenotype_cases: Bitmap::new(),
            firth: Err(
                crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed,
            ),
            harmonization_coding: HarmonizationCoding::new(
                DatasetGenotypeCoding::STANDARD,
                n as u32,
            ),
        }
    }

    /// Swapped-row fixture shaped like reference_alignment pos 2: stored
    /// `encoded_homs` are parquet REF homs (C/C), not ALT (T/T).
    fn swapped_pos2_like_variant() -> ETXRoaringGenotype {
        let mut variant = ETXRoaringGenotype::new("chr1:2:C:T".to_string());
        for i in 0..3 {
            variant.hets.add(i);
        }
        for i in 3..6 {
            variant.encoded_homs.add(i);
        }
        for i in 8..12 {
            variant.encoded_homs.add(i);
        }
        variant.missings.add(7);
        variant.set_encoded_allele_is_alt(false);
        variant
    }

    #[test]
    fn swapped_scored_genotype_uses_orientation_scratch_without_harmonization_flip() {
        use empiroar_core::genotype_orientation::orientation_aware_counts;

        let n = 12u32;
        let variant = swapped_pos2_like_variant();
        let cohort_mask = Bitmap::from_range(0..n);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask.clone(), None, |_, _| {});
        let cases = Bitmap::new();

        let (raw_n_het, raw_n_hom_alt, _) = orientation_aware_counts(&variant, &cohort_mask, false);
        assert_eq!(
            (raw_n_het, raw_n_hom_alt),
            (3, 1),
            "parquet ALT=T: 3 het, 1 hom-alt (sample 6), 7 hom-ref in stored encoded_homs"
        );
        assert!(
            variant.encoded_homs.contains(3),
            "stored bitmap must list sample 3 in encoded_homs (REF hom under Swapped)"
        );

        let mut pair_scratch = PairBitmapScratch::default();
        let build = expect_harmonized_binary(
            &variant,
            &cohort,
            &cases,
            &cohort_mask,
            true,
            harmonization_coding(false, n),
            &RegressionType::ScoreTest,
            &mut pair_scratch,
        );
        assert!(
            !build.flipped,
            "mean < 1.0: harmonization flip must stay off to exercise orientation-only path"
        );

        assert_eq!(
            build.genotype_slot,
            HarmonizedGenotypeSlot::OrientationScratch,
            "swapped rows must canonicalize into orientation scratch"
        );

        let variant_scored = build.scored_genotype(&variant, &pair_scratch);
        assert_ne!(
            variant_scored.encoded_homs.to_vec(),
            variant.encoded_homs.to_vec(),
            "scored view must use canonicalized hom-alt bitmap, not raw Swapped storage"
        );
        assert!(
            !variant_scored.encoded_homs.contains(3),
            "sample 3 is parquet REF hom; carrier hom-alt bitmap must not include it"
        );
        assert!(
            variant_scored.encoded_homs.contains(6),
            "sample 6 is implicit parquet ALT hom after canonicalize"
        );

        let (scored_n_het, scored_n_hom_alt, _) =
            orientation_aware_counts(variant_scored, &cohort_mask, true);
        assert_eq!(
            (scored_n_het, scored_n_hom_alt),
            (raw_n_het, raw_n_hom_alt),
            "canonicalized carrier bitmaps must match oriented counts"
        );

        let projection = make_projection_n(n as usize);
        let timing = SampleSetTestTimingAccumulator::default();
        let mut regression_scratch = BinaryRegressionScratch::default();
        let (_, _, _, hom_count, _, _, _) = compute_carrier_score_with_scratch(
            variant_scored,
            build.flipped,
            &projection.nonzero_weight_mask,
            &projection,
            &mut regression_scratch,
            &timing,
        );
        assert_eq!(
            hom_count, raw_n_hom_alt as usize,
            "carrier loop hom-alt count must follow parquet ALT, not stored REF homs"
        );
        assert_ne!(
            hom_count,
            variant.encoded_homs.cardinality() as usize,
            "pre-fix bug treated all stored encoded_homs as hom-alt (would be 7)"
        );
    }

    #[test]
    fn tier_a_swapped_pos2_no_flip_carrier_score_uses_source_bitmaps() {
        use empiroar_core::genotype_orientation::{
            encode_to_minor_allele_into, orientation_aware_counts,
        };

        let n = 12u32;
        let source = swapped_pos2_like_variant();
        let mut variant = ETXRoaringGenotype::new(source.variant_id.clone());
        let flip = encode_to_minor_allele_into(&source, false, None, n, &mut variant);
        variant.set_encoded_allele_flip(flip);
        assert!(!variant.encoded_allele_is_alt());
        assert!(!flip);
        let cohort_mask = Bitmap::from_range(0..n);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask.clone(), None, |_, _| {});
        let cases = Bitmap::new();

        let (raw_n_het, raw_n_hom_alt, _) = orientation_aware_counts(&variant, &cohort_mask, true);
        assert_eq!((raw_n_het, raw_n_hom_alt), (3, 1));

        let mut pair_scratch = PairBitmapScratch::default();
        let build = expect_harmonized_binary(
            &variant,
            &cohort,
            &cases,
            &cohort_mask,
            true,
            harmonization_coding(true, n),
            &RegressionType::ScoreTest,
            &mut pair_scratch,
        );
        assert_eq!(
            build.genotype_slot,
            HarmonizedGenotypeSlot::Source,
            "tier-A no-flip storage is already ALT-coded"
        );

        let variant_scored = build.scored_genotype(&variant, &pair_scratch);
        let projection = make_projection_n(n as usize);
        let timing = SampleSetTestTimingAccumulator::default();
        let mut regression_scratch = BinaryRegressionScratch::default();
        let (_, _, _, hom_count, _, _, _) = compute_carrier_score_with_scratch(
            variant_scored,
            build.flipped,
            &projection.nonzero_weight_mask,
            &projection,
            &mut regression_scratch,
            &timing,
        );
        assert_eq!(hom_count, raw_n_hom_alt as usize);
    }

    #[test]
    fn alt_major_score_table_stays_on_stored_alt() {
        let n = 64u32;
        let mut variant = ETXRoaringGenotype::new("chr1:3250:A:G".to_string());
        for idx in 0..n {
            if ![0, 1, 32, 33].contains(&idx) {
                variant.encoded_homs.add(idx);
            }
        }
        let cohort_mask = Bitmap::from_range(0..n);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask.clone(), None, |_, _| {});
        let cases = Bitmap::from_range(0..32);
        let mut scratch = PairBitmapScratch::default();
        let build = expect_harmonized_binary(
            &variant,
            &cohort,
            &cases,
            &cohort_mask,
            true,
            harmonization_coding(false, n),
            &RegressionType::ScoreTest,
            &mut scratch,
        );
        assert!(!build.flipped, "score stays on stored ALT");
        assert_eq!(build.table.n_alt_alleles, 120);
        assert_eq!(build.table.n_ref_alleles, 8);
        assert_eq!(build.genotype_slot, HarmonizedGenotypeSlot::Source);
    }

    /// `encoded_allele_is_alt = false` stores the roar ref in
    /// `encoded_homs`. The scored genotype is the parquet-ALT view, and
    /// the row's effect allele is the roar alt of that view, not the stored
    /// bitmap's label.
    #[test]
    fn swapped_row_reports_roar_alt_as_effect_allele() {
        use crate::string_interner::StringInterner;
        use empiroar_core::variant_alleles::VariantAlleles;
        use empiroar_genotype_io::genetic_entity_repo::DecodedVariantIdentity;

        let n = 12u32;
        let variant = swapped_pos2_like_variant();
        let sample_ids: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        let processor = VectorizedBatchProcessorBuilder::new(
            sample_ids,
            VectorizedBatchConfig::default(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor");
        let interner = StringInterner::new();
        let decoded = DecodedVariantIdentity {
            chrom: "chr1".to_string(),
            position: 2,
            alleles: Some(Arc::new(VariantAlleles::new(
                Arc::from("C"),
                Arc::from("T"),
            ))),
        };
        let identity =
            crate::vectorized_batch_processor::variant_identity::VariantIdentity::from_decoded(
                &decoded, &interner,
            );
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(variant.variant_id.clone(), identity);
        processor.set_variant_metadata(Arc::new(metadata));

        let cohort_mask = Bitmap::from_range(0..n);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask.clone(), None, |_, _| {});
        let cases = Bitmap::new();
        let mut pair_scratch = PairBitmapScratch::default();
        let build = expect_harmonized_binary(
            &variant,
            &cohort,
            &cases,
            &cohort_mask,
            true,
            harmonization_coding(false, n),
            &RegressionType::ScoreTest,
            &mut pair_scratch,
        );
        assert!(
            !build.flipped,
            "this fixture is the orientation-only path, not the cohort-minor recode"
        );
        assert!(
            !variant.encoded_allele_is_alt(),
            "the fixture must be the swapped storage contract"
        );

        let pair = VariantPhenotypePair {
            variant_id: variant.variant_id.clone(),
            phenotype_id: Arc::from("phe"),
        };
        let row = score_insufficient_information_result(
            &processor,
            &pair,
            &processor
                .variant_identity(&pair.variant_id)
                .expect("installed identity"),
            build.table,
            "all_samples",
            Some(0.5),
            build.flipped,
        );
        let mut row = row;
        row.finalize_with_fisher_fallback(
            crate::vectorized_batch_processor::FisherHeadline::default(),
        );

        assert_eq!(row.effect_allele(), Some("T"));
        assert_eq!(row.other_allele(), Some("C"));
        assert_eq!(row.position, 2);
    }

    /// Swapped storage, ALT major after decode. `run_chosen_test` is private,
    /// so the row enters through `process_variants_with_sample_filter`, which
    /// is the only production caller of that function. The scored genotype is
    /// then wrapped and refit on the same projection and offsets the score
    /// path cached, and that beta must match dense Firth on the decoded ALT
    /// dosage. Walking the raw swapped bitmaps picks the opposite sign.
    #[test]
    fn swapped_alt_major_firth_beta_matches_dense_on_decoded_alt() {
        use super::variant_selection::VariantSelection;
        use crate::entities::ResultStatus;
        use crate::vectorized_batch_processor::firth_path::{
            dense_fit_on_stored_alt, fit_firth_with_canonical_compact_carriers, StoredAltGenotype,
        };
        use empiroar_identity::sample_utils::SampleFilterBuilder;

        let n = 400u32;
        let mut variant = ETXRoaringGenotype::new("chr1:2:C:T".to_string());
        // Stored `encoded_homs` are REF homs. After canonicalize the rare
        // class is 10 hets and 10 hom-ref, split across both phenotype arms
        // so no contingency cell is zero. Mean decoded dosage is above 1
        // and MAC is 30, under the default sparse cutoff. Most of those
        // rare REF copies are controls, so the ALT beta is positive.
        for i in 0..2 {
            variant.hets.add(i);
        }
        for i in 200..208 {
            variant.hets.add(i);
        }
        for i in 2..4 {
            variant.encoded_homs.add(i);
        }
        for i in 208..216 {
            variant.encoded_homs.add(i);
        }
        variant.set_encoded_allele_is_alt(false);

        let mut cases = Bitmap::new();
        for i in 0..n / 2 {
            cases.add(i);
        }
        let phenotype = empiroar_core::phenotype::PhenotypeBitmap {
            id: "phe_swapped_alt_major".to_string(),
            cases,
            missing: Bitmap::new(),
        };
        let sample_ids: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        let mut config = VectorizedBatchConfig::default();
        config.firth_pvalue_threshold = 1.0;
        config.set_min_cell_count_threshold(1);
        config.spa_enabled = false;
        let processor = VectorizedBatchProcessorBuilder::new(
            sample_ids,
            config,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor");
        crate::vectorized_batch_processor::null_model::precompute_null_models(
            &processor,
            std::slice::from_ref(&phenotype),
        )
        .expect("null models");

        let sample_filter = SampleFilterBuilder::from_sample_count(n);
        let mut results = processor
            .process_variants_with_sample_filter(
                &[variant.clone()],
                VariantSelection::all(1),
                std::slice::from_ref(&phenotype),
                &sample_filter,
                "all_samples",
            )
            .expect("process variants");
        let row = results.pop().expect("one row");
        assert_eq!(
            row.regression_type,
            RegressionType::FirthRegression,
            "score p must fall through to Firth, got {:?} status {:?}",
            row.error_kind,
            row.result_status
        );
        assert_eq!(row.result_status, ResultStatus::Ok);
        let emitted = f64::from(row.beta.expect("firth beta"));
        let emitted_or = f64::from(row.firth_odds_ratio.expect("firth odds ratio"));
        let or_rel = (emitted_or - emitted.exp()).abs() / emitted.exp().abs().max(1.0);
        assert!(or_rel < 1e-5, "emitted odds ratio {emitted_or}");

        let cohort_mask = Bitmap::from_range(0..n);
        let cohort = PhenotypeEligibleCohort::build(cohort_mask.clone(), None, |_, _| {});
        let mut pair_scratch = PairBitmapScratch::default();
        let build = expect_harmonized_binary(
            &variant,
            &cohort,
            &phenotype.cases,
            &cohort_mask,
            true,
            harmonization_coding(false, n),
            &RegressionType::ScoreTest,
            &mut pair_scratch,
        );
        assert_eq!(
            build.genotype_slot,
            HarmonizedGenotypeSlot::OrientationScratch
        );
        let scored = build.scored_genotype(&variant, &pair_scratch);
        assert!(
            scored.encoded_allele_is_alt(),
            "canonicalize sets encoded_allele_is_alt; the scored wrap must not decode again"
        );
        // Decoding the raw swapped row lands on the same bitmaps the score
        // path already built. The scored wrap does not decode again.
        let mut decode_scratch = ETXRoaringGenotype::new(String::new());
        let decoded = StoredAltGenotype::decode(
            DatasetGenotypeCoding::STANDARD,
            &variant,
            n,
            &mut decode_scratch,
        )
        .expect("decode swapped row")
        .genotype();
        assert_eq!(decoded.encoded_homs.to_vec(), scored.encoded_homs.to_vec());
        let n_decoded_alt_hom = scored.encoded_homs.and_cardinality(&cohort_mask) as f64;
        let n_het = scored.hets.and_cardinality(&cohort_mask) as f64;
        let mean = (2.0 * n_decoded_alt_hom + n_het) / f64::from(n);
        assert!(mean > 1.0, "decoded ALT must be major, mean {mean}");
        assert!(
            !variant.encoded_homs.contains(10),
            "sample 10 is a decoded ALT hom and must not sit in stored encoded_homs"
        );
        assert!(scored.encoded_homs.contains(10));
        assert!(
            variant.encoded_homs.contains(2),
            "sample 2 is a stored REF hom"
        );
        assert!(!scored.encoded_homs.contains(2));

        // The projection, with its Firth null state, `run_chosen_test`
        // scored with.
        let projection = processor
            .cached_score_projection(&phenotype.id, "all_samples", "chr1")
            .expect("score path kept the projection");
        let firth = projection.firth_null().expect("Firth null state");
        let offsets = firth.offsets();

        let dispatched = fit_firth_with_canonical_compact_carriers(
            &processor,
            StoredAltGenotype::from_scored(scored),
            &phenotype,
            firth,
            None,
        )
        .expect("scored dispatcher");
        assert!(dispatched.converged);
        // The emitted row stores beta as f32. The refit is the same f64 the
        // stamp rounded.
        assert_eq!(dispatched.beta as f32, emitted as f32);
        assert!(
            (dispatched.beta - emitted).abs() < 1e-6,
            "dispatcher {} emitted {emitted}",
            dispatched.beta
        );

        let dense = dense_fit_on_stored_alt(scored, &phenotype, projection.as_ref(), offsets)
            .expect("dense on decoded ALT");
        let dbeta = (emitted - dense.effect).abs();
        assert!(
            dbeta < 2e-3,
            "emitted beta {emitted} dense {} diff {dbeta:.3e}",
            dense.effect
        );
        assert!(
            emitted.signum() == dense.effect.signum() && emitted > 0.0,
            "ALT-major swapped row must keep the decoded-ALT sign, emitted {emitted}"
        );

        // A raw walk of the swapped bitmaps treats stored REF homs as ALT
        // homs. That dosage is the complement, so its dense beta has the
        // wrong sign. Production wraps the scored borrow, which harmonization
        // has already decoded.
        let raw = dense_fit_on_stored_alt(&variant, &phenotype, projection.as_ref(), offsets)
            .expect("raw swapped walk");
        assert!(
            raw.effect.signum() != emitted.signum(),
            "raw swapped walk beta {} must oppose emitted {emitted}",
            raw.effect
        );
    }
}
