//! Builds the fast-SPA inputs (`crate::spa`) from the score path's bitmaps
//! and `alpha`. It forms `X alpha` over the projection set (O(N p) per
//! variant) and walks the rare-allele carriers.
//!
//! Portions of this module are derived from REGENIE (https://github.com/rgcgithub/regenie).
//! Copyright (c) 2020-2021 Joelle Mbatchou, Andrey Ziyatdinov & Jonathan Marchini.
//! Licensed under the MIT License; see THIRD_PARTY_NOTICES.md at the repository root.

use super::*;
use crate::spa::{run_spa, FastSpaCarriers, SpaBoundsInput, SpaConfig, SpaFailure, SpaResult};
use croaring::Bitmap;

/// One sample's contribution to the fast CGF and the support bookkeeping.
///
/// `g_value` is the dosage in the orientation the assembly is solving.
/// Dosage 0 is a real residual (`−x_alpha`): the caller must not skip it.
/// The dense pass assumed every sample was a non-carrier, so this undoes
/// that assumption and adds the actual residual.
///
/// The support center takes this residual, not raw `g`. Raw dosage
/// overstates the center by `hᵢμᵢ`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_sample(
    local: usize,
    g_value: f64,
    weights: &[f64],
    residuals: &[f64],
    x_alpha: &[f64],
    carrier_gmod: &mut Vec<f64>,
    carrier_phat: &mut Vec<f64>,
    carrier_pos_gmod_sum: &mut f64,
    carrier_neg_gmod_sum: &mut f64,
    nc_correction_pos: &mut f64,
    nc_correction_neg: &mut f64,
    nc_val_a_correction: &mut f64,
    val_d: &mut f64,
    carrier_gres_sq_sum: &mut f64,
) {
    let x_alpha_i = x_alpha[local];
    let phat_i = phat_from_residual(residuals[local]);
    let w_i = weights[local];
    let gmod_assumed_nc = -x_alpha_i;
    let gmod_actual = g_value - x_alpha_i;

    if gmod_assumed_nc > 0.0 {
        *nc_correction_pos += gmod_assumed_nc;
    } else {
        *nc_correction_neg += gmod_assumed_nc;
    }
    if gmod_actual > 0.0 {
        *carrier_pos_gmod_sum += gmod_actual;
    } else {
        *carrier_neg_gmod_sum += gmod_actual;
    }

    carrier_gmod.push(gmod_actual);
    carrier_phat.push(phat_i);
    *val_d += gmod_actual * phat_i;
    *carrier_gres_sq_sum += w_i * gmod_actual * gmod_actual;
    *nc_val_a_correction += gmod_assumed_nc * phat_i;
}

/// Carrier walk. Maps each master index into the projection and accumulates
/// it. A master the projection does not contain is skipped.
#[inline]
#[allow(clippy::too_many_arguments)]
fn process_carriers(
    masters: impl IntoIterator<Item = u32>,
    g_value: f64,
    master_to_local: &[u32],
    weights: &[f64],
    residuals: &[f64],
    x_alpha: &[f64],
    carrier_gmod: &mut Vec<f64>,
    carrier_phat: &mut Vec<f64>,
    carrier_pos_gmod_sum: &mut f64,
    carrier_neg_gmod_sum: &mut f64,
    nc_correction_pos: &mut f64,
    nc_correction_neg: &mut f64,
    nc_val_a_correction: &mut f64,
    val_d: &mut f64,
    carrier_gres_sq_sum: &mut f64,
) {
    for master_u32 in masters {
        let master_idx = master_u32 as usize;
        if master_idx >= master_to_local.len() {
            continue;
        }
        let local = master_to_local[master_idx];
        if local == NOT_IN_PROJECTION {
            continue;
        }
        accumulate_sample(
            local as usize,
            g_value,
            weights,
            residuals,
            x_alpha,
            carrier_gmod,
            carrier_phat,
            carrier_pos_gmod_sum,
            carrier_neg_gmod_sum,
            nc_correction_pos,
            nc_correction_neg,
            nc_val_a_correction,
            val_d,
            carrier_gres_sq_sum,
        );
    }
}

/// Null probability recovered from a binary residual.
///
/// `y = 1` leaves `r = 1 − μ > 0`; `y = 0` leaves `r = −μ < 0`. The null fit
/// clamps `μ` into `(0, 1)`; this repeats that clamp so both SPA loops share it.
#[inline]
fn phat_from_residual(residual: f64) -> f64 {
    let y = if residual > 0.0 { 1.0 } else { 0.0 };
    (y - residual).clamp(1e-15, 1.0 - 1e-15)
}

struct SpaAssembly {
    input: SpaBoundsInput,
    fast: FastSpaCarriers,
    config: SpaConfig,
    /// Score SPA actually solved, in the same orientation as `input` and `fast`.
    ///
    /// Equals the caller's ALT score when stored ALT is already the minor
    /// allele. Negated when the assembly recoded to the cohort minor allele
    /// (`g' = 2 - g`). The caller keeps the original ALT score for the headline.
    score_u: f64,
    /// True when stored ALT was the common allele (`mean dosage > 1`) and the
    /// assembly solved `g' = 2 - g` with `score_u` negated. Tests are the
    /// only readers. A release build denies that as dead code.
    #[cfg(test)]
    recoded_to_minor: bool,
}

fn assemble_spa_from_carrier(
    carrier: &mut BinaryRegressionScratch,
    valid_samples: &Bitmap,
    projection: &PrecomputedProjection,
    score_u: f64,
    information: f64,
) -> SpaAssembly {
    let n_samples = projection.design.sample_indices().len();
    let n_covars = projection.design.n_covars();
    carrier.size_x_alpha(n_samples);
    carrier.carrier_gmod.clear();
    carrier.carrier_phat.clear();

    let n_het = carrier.het_bitmap.cardinality();
    let n_missing = carrier.missing_bitmap.cardinality();
    // Same rare-allele decision as sparse Firth. The universe here is the
    // tested cohort. Firth passes the nonzero-weight mask. The helper does
    // not pick one. Score negation and the `h' = 2 - Xα` rewrite stay here:
    // the fast CGF's quadratic background is only valid for the rare allele.
    // The caller's ALT score stays untouched for the headline beta.
    let orientation = empiroar_core::genotype_orientation::rare_allele_orientation_into(
        &mut carrier.spa_rare_homs,
        &carrier.het_bitmap,
        &carrier.hom_bitmap,
        &carrier.missing_bitmap,
        valid_samples,
    );
    let alt_is_major = orientation.alt_is_major;
    let internal_score_u = if alt_is_major { -score_u } else { score_u };

    let master_to_local = projection.design.master_to_projection();
    let weights = projection
        .weights
        .as_slice()
        .expect("weights should be contiguous");
    let residuals = projection
        .residuals
        .as_slice()
        .expect("residuals should be contiguous");

    debug_assert_eq!(
        carrier.alpha.len(),
        n_covars,
        "score path should have stored alpha of size n_covars",
    );
    let alpha_view = ndarray::ArrayView1::from(&carrier.alpha[..n_covars]);
    let x_alpha = &mut carrier.x_alpha[..n_samples];
    ndarray::linalg::general_mat_vec_mul(
        1.0,
        projection.design.matrix(),
        &alpha_view,
        0.0,
        &mut ndarray::ArrayViewMut1::from(&mut *x_alpha),
    );
    // ALT-major: h' = 2 − Xα. The rare-carrier formula is `g' − x_alpha`, and
    // the non-carrier formula is `−x_alpha`, so the buffer must hold h'
    // itself. `Xα − 2` is −h' and puts the negated score outside the support.
    // The common ALT homozygotes stay in the quadratic background: after this
    // rewrite their residual is O(MAC / N), which is the approximation the
    // fast CGF already makes for a rare allele.
    if alt_is_major {
        for xa in x_alpha {
            *xa = 2.0 - *xa;
        }
    }

    // Hom indices are copied out before the carrier walk mutably borrows the
    // rest of this scratch. The helper already restricted both orientations
    // to `valid_samples`.
    carrier.spa_rare_hom_indices.clear();
    carrier
        .spa_rare_hom_indices
        .extend(carrier.spa_rare_homs.iter());
    let n_rare_homs = carrier.spa_rare_hom_indices.len() as u64;

    let BinaryRegressionScratch {
        ref het_bitmap,
        ref missing_bitmap,
        ref spa_rare_hom_indices,
        ref x_alpha,
        ref mut carrier_gmod,
        ref mut carrier_phat,
        ..
    } = *carrier;
    let x_alpha_slice: &[f64] = &x_alpha[..n_samples];
    let hom_dosage = orientation.hom_dosage;
    let missing_dosage = orientation.missing_dosage;

    let mut nc_pos_sum_all = 0.0_f64;
    let mut nc_neg_sum_all = 0.0_f64;
    let mut nc_val_a_all = 0.0_f64;
    for i in 0..n_samples {
        let xa = x_alpha_slice[i];
        let g_assumed = -xa;
        if g_assumed > 0.0 {
            nc_pos_sum_all += g_assumed;
        } else {
            nc_neg_sum_all += g_assumed;
        }
        let phat_i = phat_from_residual(residuals[i]);
        nc_val_a_all += g_assumed * phat_i;
    }

    let mut carrier_pos_gmod_sum = 0.0_f64;
    let mut carrier_neg_gmod_sum = 0.0_f64;
    let mut nc_correction_pos = 0.0_f64;
    let mut nc_correction_neg = 0.0_f64;
    let mut nc_val_a_correction = 0.0_f64;
    let mut val_d = 0.0_f64;
    let mut carrier_gres_sq_sum = 0.0_f64;
    let n_carriers = (n_het + n_rare_homs + n_missing) as usize;
    carrier_gmod.reserve(n_carriers);
    carrier_phat.reserve(n_carriers);

    process_carriers(
        het_bitmap.iter(),
        1.0,
        master_to_local,
        weights,
        residuals,
        x_alpha_slice,
        carrier_gmod,
        carrier_phat,
        &mut carrier_pos_gmod_sum,
        &mut carrier_neg_gmod_sum,
        &mut nc_correction_pos,
        &mut nc_correction_neg,
        &mut nc_val_a_correction,
        &mut val_d,
        &mut carrier_gres_sq_sum,
    );
    // Rare-allele homozygotes from `rare_allele_orientation_into`. ALT-major
    // this is the REF complement. ALT-minor it is the stored ALT hom bitmap.
    process_carriers(
        spa_rare_hom_indices.iter().copied(),
        hom_dosage,
        master_to_local,
        weights,
        residuals,
        x_alpha_slice,
        carrier_gmod,
        carrier_phat,
        &mut carrier_pos_gmod_sum,
        &mut carrier_neg_gmod_sum,
        &mut nc_correction_pos,
        &mut nc_correction_neg,
        &mut nc_val_a_correction,
        &mut val_d,
        &mut carrier_gres_sq_sum,
    );
    if n_missing > 0 {
        process_carriers(
            missing_bitmap.iter(),
            missing_dosage,
            master_to_local,
            weights,
            residuals,
            x_alpha_slice,
            carrier_gmod,
            carrier_phat,
            &mut carrier_pos_gmod_sum,
            &mut carrier_neg_gmod_sum,
            &mut nc_correction_pos,
            &mut nc_correction_neg,
            &mut nc_val_a_correction,
            &mut val_d,
            &mut carrier_gres_sq_sum,
        );
    }

    let pos_sum_total = (nc_pos_sum_all - nc_correction_pos) + carrier_pos_gmod_sum;
    let neg_sum_total = (nc_neg_sum_all - nc_correction_neg) + carrier_neg_gmod_sum;
    // `val_d` is the only carrier linear sum, so the support center cannot
    // drift from the CGF centering term. The dense pass and the carrier walk
    // already share the orientation `x_alpha` holds.
    let val_a = (nc_val_a_all - nc_val_a_correction) + val_d;
    let val_c = information.sqrt();
    // `information` was computed in stored-ALT coding and the carrier sum in
    // rare-allele coding. V is unchanged by `g -> 2 - g` because the design
    // always holds the intercept in column 0 (the design-matrix builder adds
    // it and covariate preflight never drops it), so the subtraction is valid.
    let val_b = information - carrier_gres_sq_sum;
    let input = SpaBoundsInput {
        gmod: vec![pos_sum_total, neg_sum_total],
        val_c,
        val_a,
    };
    let fast = FastSpaCarriers::from_carriers(
        carrier_gmod.as_slice(),
        carrier_phat.as_slice(),
        val_b,
        val_d,
        val_c,
    );

    SpaAssembly {
        input,
        fast,
        config: SpaConfig::default(),
        score_u: internal_score_u,
        #[cfg(test)]
        recoded_to_minor: alt_is_major,
    }
}

pub(super) fn run_spa_correction(
    carrier: &mut BinaryRegressionScratch,
    valid_samples: &Bitmap,
    projection: &PrecomputedProjection,
    score_u: f64,
    information: f64,
) -> Result<SpaResult, SpaFailure> {
    let assembled =
        assemble_spa_from_carrier(carrier, valid_samples, projection, score_u, information);
    run_spa(
        assembled.score_u,
        information,
        &assembled.input,
        &assembled.fast,
        &assembled.config,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eligible_cohort::PhenotypeEligibleCohort;
    use crate::spa::SpaFailure;
    use crate::vectorized_batch_processor::{gapped_master, gapped_masters};
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::{
        DatasetGenotypeCoding, HarmonizationCoding, VariantOrientation,
    };
    use ndarray::{Array1, Array2};

    /// Fixture: 1_000 samples, 980 ALT homozygotes, 20 reference
    /// homozygotes, 100 cases among the ALT homozygotes. Intercept-only null
    /// with `μ = 0.1` and genotype projection `Xα = 1.96`. Projection position
    /// `i` is master sample [`gapped_master`]`(i)`.
    const N: usize = 1000;
    const N_HOM: usize = 980;
    const N_CASES: usize = 100;
    const MU: f64 = 0.1;
    const H: f64 = 1.96;

    fn issue_1101_projection() -> PrecomputedProjection {
        let projection_bitmap = gapped_masters(0..N as u32);
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let gate_is_full = cohort.nonzero_weight_gate_is_full(&projection_bitmap);
        let residuals: Vec<f64> = (0..N)
            .map(|i| if i < N_CASES { 1.0 - MU } else { -MU })
            .collect();
        let weight = MU * (1.0 - MU);
        // Intercept column, so X'WX = N * w and X'r = Σ r.
        let xtwx = N as f64 * weight;
        let xtr = residuals.iter().sum::<f64>();
        PrecomputedProjection {
            design: ProjectionDesign::for_test(
                Array2::from_elem((N, 1), 1.0),
                (0..N).map(gapped_master).collect(),
            ),
            residuals: Array1::from_vec(residuals),
            weights: Array1::from_elem(N, weight),
            inv_xtwx: Array2::from_elem((1, 1), 1.0 / xtwx),
            xtr: Array1::from_elem(1, xtr),
            n_samples: N,
            projection_samples_bitmap: projection_bitmap.clone(),
            nonzero_weight_mask: projection_bitmap,
            gate_is_full,
            cohort,
            phenotype_cases: gapped_masters(0..N_CASES as u32),
            firth: Err(
                crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed,
            ),
            harmonization_coding: HarmonizationCoding::new(
                DatasetGenotypeCoding::STANDARD,
                gapped_master(N) as u32,
            ),
        }
    }

    /// [`scratch_with_carriers`] over [`issue_1101_projection`] positions.
    fn issue_scratch(
        het: impl IntoIterator<Item = u32>,
        hom: impl IntoIterator<Item = u32>,
        missing: impl IntoIterator<Item = u32>,
        h: f64,
    ) -> BinaryRegressionScratch {
        let masters = |positions: Bitmap| positions.iter().collect::<Vec<_>>();
        scratch_with_carriers(
            masters(gapped_masters(het)),
            masters(gapped_masters(hom)),
            masters(gapped_masters(missing)),
            h,
        )
    }

    fn scratch_with_carriers(
        het: impl IntoIterator<Item = u32>,
        hom: impl IntoIterator<Item = u32>,
        missing: impl IntoIterator<Item = u32>,
        h: f64,
    ) -> BinaryRegressionScratch {
        let mut scratch = BinaryRegressionScratch::default();
        scratch.het_bitmap = Bitmap::of(&het.into_iter().collect::<Vec<_>>());
        scratch.hom_bitmap = Bitmap::of(&hom.into_iter().collect::<Vec<_>>());
        scratch.missing_bitmap = Bitmap::of(&missing.into_iter().collect::<Vec<_>>());
        // The design is a column of ones, so Xα = alpha.
        scratch.store_alpha(&[h]);
        scratch
    }

    fn homozygote_scratch(h: f64) -> BinaryRegressionScratch {
        issue_scratch([], 0..N_HOM as u32, [], h)
    }

    fn dense_center(
        g: impl Fn(usize) -> f64,
        h_of: impl Fn(usize) -> f64,
        mu_of: impl Fn(usize) -> f64,
    ) -> (f64, f64, f64) {
        let mut center = 0.0;
        let mut pos = 0.0;
        let mut neg = 0.0;
        for i in 0..N {
            let r = g(i) - h_of(i);
            center += r * mu_of(i);
            if r > 0.0 {
                pos += r;
            } else if r < 0.0 {
                neg += r;
            }
        }
        (center, neg - center, pos - center)
    }

    fn assembled(
        scratch: &mut BinaryRegressionScratch,
        projection: &PrecomputedProjection,
    ) -> (f64, f64, f64) {
        let assembled = assemble_spa_from_carrier(
            scratch,
            &projection.projection_samples_bitmap,
            projection,
            0.0,
            1.0,
        );
        let mut lim_low = 0.0;
        let mut lim_high = 0.0;
        for g in &assembled.input.gmod {
            if *g < 0.0 {
                lim_low += g;
            } else {
                lim_high += g;
            }
        }
        lim_low -= assembled.input.val_a;
        lim_high -= assembled.input.val_a;
        (assembled.input.val_a, lim_low, lim_high)
    }

    fn assert_production_spa_accepts(
        projection: &PrecomputedProjection,
        scratch: &mut BinaryRegressionScratch,
        g: impl Fn(usize) -> f64,
        h_of: impl Fn(usize) -> f64,
    ) {
        let weights = projection
            .weights
            .as_slice()
            .expect("weights should be contiguous");
        let residuals = projection
            .residuals
            .as_slice()
            .expect("residuals should be contiguous");
        let mut score_u = 0.0;
        let mut information = 0.0;
        for i in 0..N {
            let dosage_residual = g(i) - h_of(i);
            // y − μ is the phenotype residual the null fit stored.
            score_u += dosage_residual * residuals[i];
            information += weights[i] * dosage_residual * dosage_residual;
        }
        let (_, low, high) = assembled(scratch, projection);
        assert!(
            low < score_u && score_u < high,
            "residualized score {score_u} must lie in ({low}, {high})"
        );
        let result = run_spa_correction(
            scratch,
            &projection.projection_samples_bitmap,
            projection,
            score_u,
            information,
        );
        assert!(
            result.is_ok(),
            "production SPA rejected residualized score {score_u} in ({low}, {high}): {result:?}"
        );
        let solved = assemble_spa_from_carrier(
            scratch,
            &projection.projection_samples_bitmap,
            projection,
            score_u,
            information,
        );
        // The assembly solves the cohort minor allele. An ALT-major scratch
        // negates the caller's score, so the closed boundary that must still
        // fail is the negation of the reported minor-coded support.
        let boundary = if solved.recoded_to_minor {
            [-high, -low]
        } else {
            [low, high]
        };
        for outside in boundary {
            let err = run_spa_correction(
                scratch,
                &projection.projection_samples_bitmap,
                projection,
                outside,
                information,
            )
            .expect_err("closed support boundary must still fail");
            assert!(
                matches!(err, SpaFailure::SolvabilityBoundViolation),
                "score {outside} against support ({low}, {high}) returned {err:?}"
            );
        }
        // The solved score is the only record of the flip. An ALT-major caller
        // score must be negated exactly once; dropping the flip or applying it
        // twice fails this.
        if solved.recoded_to_minor {
            assert!(
                (solved.score_u + score_u).abs() < 1e-9,
                "ALT-major solved score {} is not the negation of {score_u}",
                solved.score_u
            );
        } else {
            assert!(
                (solved.score_u - score_u).abs() < 1e-9,
                "minor-coded solved score {} left the caller score {score_u}",
                solved.score_u
            );
        }
    }

    fn assert_center_matches_dense(
        g: impl Fn(usize) -> f64,
        h: f64,
        scratch: &mut BinaryRegressionScratch,
    ) {
        let projection = issue_1101_projection();
        let (center, low, high) = assembled(scratch, &projection);
        let (dense, dense_low, dense_high) = dense_center(&g, |_| h, |_| MU);
        assert!(
            (center - dense).abs() < 1e-9,
            "assembled center {center} != dense center {dense}"
        );
        assert!(
            (low - dense_low).abs() < 1e-9 && (high - dense_high).abs() < 1e-9,
            "support ({low}, {high}) != dense ({dense_low}, {dense_high})"
        );
    }

    #[test]
    fn issue_1101_homozygote_center_matches_dense_and_contains_score() {
        let mut scratch = homozygote_scratch(H);
        let g = |i: usize| if i < N_HOM { 2.0 } else { 0.0 };
        assert_center_matches_dense(&g, H, &mut scratch);

        let projection = issue_1101_projection();
        // Residualized U equals raw Σ g(y−μ) = 4 on this intercept-null fixture
        // because Σ(y−μ) = 0 and H is constant. The sum is the quantity SPA sees.
        let score_u: f64 = (0..N).map(|i| (g(i) - H) * projection.residuals[i]).sum();
        assert!(
            (score_u - 4.0).abs() < 1e-9,
            "fixture identity drifted: U={score_u}"
        );
        assert_production_spa_accepts(&projection, &mut scratch, &g, |_| H);
    }

    #[test]
    fn issue_1101_score_path_alpha_is_accepted_by_spa() {
        let projection = issue_1101_projection();
        let variant = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            Bitmap::new(),
            gapped_masters(0..N_HOM as u32),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let mut scratch = BinaryRegressionScratch::default();
        let timing = super::shared::SampleSetTestTimingAccumulator::default();
        let (score_u, information, _, _, _, _, _) =
            super::score_path::compute_carrier_score_with_scratch(
                &variant,
                false,
                &projection.projection_samples_bitmap,
                &projection,
                &mut scratch,
                &timing,
            );
        let (center, low, high) = assembled(&mut scratch, &projection);
        let (dense, _, _) = dense_center(|i| if i < N_HOM { 2.0 } else { 0.0 }, |_| H, |_| MU);
        assert!(
            (center - dense).abs() < 1e-6,
            "score-path alpha produced center {center}, dense {dense}"
        );
        assert!(
            low < score_u && score_u < high,
            "score-path U={score_u} fell outside ({low}, {high})"
        );
        let result = run_spa_correction(
            &mut scratch,
            &projection.projection_samples_bitmap,
            &projection,
            score_u,
            information,
        );
        assert!(
            result.is_ok(),
            "SPA rejected the issue fixture's score-path statistic {score_u}: {result:?}"
        );
    }

    /// Shape: 200_000 samples, case probability 0.16, five rare-allele
    /// homozygotes. One of the five is a case so the score stays inside the
    /// SPA support; all five in controls is quasi-separation and SPA declines
    /// before the p-value exists. ALT-major coding stores those five as REF
    /// homozygotes and the rest as ALT homozygotes.
    const REVERSAL_N: usize = 200_000;
    const REVERSAL_RARE_HOMS: usize = 5;
    const REVERSAL_RARE_CASES: usize = 1;
    const REVERSAL_MU: f64 = 0.16;

    fn reversal_projection() -> PrecomputedProjection {
        let projection_bitmap = Bitmap::from_range(0..REVERSAL_N as u32);
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let gate_is_full = cohort.nonzero_weight_gate_is_full(&projection_bitmap);
        let residuals: Vec<f64> = (0..REVERSAL_N)
            .map(|i| {
                let case = !(REVERSAL_RARE_CASES..REVERSAL_RARE_HOMS).contains(&i);
                if case {
                    1.0 - REVERSAL_MU
                } else {
                    -REVERSAL_MU
                }
            })
            .collect();
        let weight = REVERSAL_MU * (1.0 - REVERSAL_MU);
        let xtwx = REVERSAL_N as f64 * weight;
        let xtr = residuals.iter().sum::<f64>();
        PrecomputedProjection {
            design: ProjectionDesign::for_test(
                Array2::from_elem((REVERSAL_N, 1), 1.0),
                (0..REVERSAL_N).collect(),
            ),
            residuals: Array1::from_vec(residuals),
            weights: Array1::from_elem(REVERSAL_N, weight),
            inv_xtwx: Array2::from_elem((1, 1), 1.0 / xtwx),
            xtr: Array1::from_elem(1, xtr),
            n_samples: REVERSAL_N,
            projection_samples_bitmap: projection_bitmap.clone(),
            nonzero_weight_mask: projection_bitmap,
            gate_is_full,
            cohort,
            phenotype_cases: {
                let mut cases = Bitmap::from_range(REVERSAL_RARE_HOMS as u32..REVERSAL_N as u32);
                cases.add(0);
                cases
            },
            firth: Err(
                crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed,
            ),
            harmonization_coding: HarmonizationCoding::new(
                DatasetGenotypeCoding::STANDARD,
                REVERSAL_N as u32,
            ),
        }
    }

    /// Tight root tolerance isolates orientation from the production convergence
    /// tolerance. The production carrier walk still builds the CGF.
    fn tight_production_spa(
        scratch: &mut BinaryRegressionScratch,
        projection: &PrecomputedProjection,
        score_u: f64,
        information: f64,
    ) -> crate::spa::SpaResult {
        let mut assembled = assemble_spa_from_carrier(
            scratch,
            &projection.projection_samples_bitmap,
            projection,
            score_u,
            information,
        );
        assembled.config.tol = 1e-10;
        match crate::spa::run_spa(
            assembled.score_u,
            information,
            &assembled.input,
            &assembled.fast,
            &assembled.config,
        ) {
            Ok(result) => result,
            Err(err) => panic!(
                "production SPA must converge on the allele-reversal fixture: {err:?}; \
                 caller_U={score_u}, internal_U={}, info={information}, val_a={}, gmod={:?}",
                assembled.score_u, assembled.input.val_a, assembled.input.gmod
            ),
        }
    }

    /// Score and alpha from the production carrier walk, on the dosage the
    /// bitmaps store. SPA then reads that same scratch.
    fn production_score(
        variant: &ETXRoaringGenotype,
        projection: &PrecomputedProjection,
    ) -> (BinaryRegressionScratch, f64, f64) {
        let mut scratch = BinaryRegressionScratch::default();
        let timing = super::shared::SampleSetTestTimingAccumulator::default();
        let (score_u, information, _, _, _, _, _) =
            super::score_path::compute_carrier_score_with_scratch(
                variant,
                false,
                &projection.projection_samples_bitmap,
                projection,
                &mut scratch,
                &timing,
            );
        (scratch, score_u, information)
    }

    /// Exact CGF: every sample is a carrier, so the quadratic background is empty.
    /// This is the orientation-invariant reference, not the production walk.
    fn full_cgf_p(major: bool) -> f64 {
        let n = REVERSAL_N;
        let mu = REVERSAL_MU;
        let minor_mean = (2.0 * REVERSAL_RARE_HOMS as f64) / n as f64;
        let h = if major { 2.0 - minor_mean } else { minor_mean };
        let g: Vec<f64> = (0..n)
            .map(|i| {
                let minor = if i < REVERSAL_RARE_HOMS { 2.0 } else { 0.0 };
                if major {
                    2.0 - minor
                } else {
                    minor
                }
            })
            .collect();
        let r: Vec<f64> = g.iter().map(|dosage| dosage - h).collect();
        // Same phenotype as `reversal_projection`: sample 0 is a case, the
        // other rare homozygotes are controls, everyone else is a case.
        let residual = |i: usize| {
            let case = !(REVERSAL_RARE_CASES..REVERSAL_RARE_HOMS).contains(&i);
            if case {
                1.0 - mu
            } else {
                -mu
            }
        };
        let variance = (0..n).map(|i| mu * (1.0 - mu) * r[i] * r[i]).sum::<f64>();
        let val_c = variance.sqrt();
        let val_a = (0..n).map(|i| r[i] * mu).sum();
        // Residualized score on an intercept null: Σ (g − h)(y − μ).
        let score_u = (0..n).map(|i| r[i] * residual(i)).sum::<f64>();
        let bounds = SpaBoundsInput {
            val_a,
            val_c,
            gmod: r.clone(),
        };
        let fast = FastSpaCarriers::from_carriers(&r, &vec![mu; n], 0.0, val_a, val_c);
        crate::spa::run_spa(
            score_u,
            variance,
            &bounds,
            &fast,
            &SpaConfig {
                tol: 1e-10,
                max_iter: 1000,
            },
        )
        .expect("full CGF must converge")
        .p_value()
    }

    #[test]
    fn fast_spa_p_is_invariant_to_allele_reversal() {
        let projection = reversal_projection();
        // Stored ALT is the rare allele: five ALT homozygotes, the rest REF.
        let minor_variant = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            Bitmap::new(),
            Bitmap::from_range(0..REVERSAL_RARE_HOMS as u32),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        // Allele reversal: those five become REF homozygotes and the rest ALT.
        let major_variant = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:G:A".to_string(),
            Bitmap::new(),
            Bitmap::from_range(REVERSAL_RARE_HOMS as u32..REVERSAL_N as u32),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let (mut minor, minor_u, minor_info) = production_score(&minor_variant, &projection);
        let (mut major, major_u, major_info) = production_score(&major_variant, &projection);
        let minor_spa = tight_production_spa(&mut minor, &projection, minor_u, minor_info);
        let major_spa = tight_production_spa(&mut major, &projection, major_u, major_info);
        let minor_p = minor_spa.p_value();
        let major_p = major_spa.p_value();
        let full_minor = full_cgf_p(false);
        let full_major = full_cgf_p(true);

        assert!(
            (full_minor - full_major).abs() < 1e-7,
            "full CGF changed under allele reversal: minor={full_minor}, major={full_major}"
        );
        // Relative. The p-value here is about 6e-5, and an absolute 1e-4
        // bound still passes when the ALT-major walk is left unflipped
        // (that gap is about 6e-5).
        assert!(
            (minor_p - full_minor).abs() <= 1e-3 * full_minor,
            "minor-carrier fast SPA {minor_p} left the full CGF {full_minor}"
        );
        assert!(
            (minor_p - major_p).abs() <= 1e-6 * minor_p,
            "fast SPA changes under allele reversal: minor={minor_p:.12}, major={major_p:.12}"
        );

        // Output beta keeps the original ALT score. run_spa returns no signed
        // effect, so a second flip would point the headline at the minor allele.
        let minor_beta = f64::from(crate::headline_effect::spa_headline_beta(
            minor_u,
            minor_spa.chi_square(),
            (1.0 / minor_info).sqrt(),
        ));
        let major_beta = f64::from(crate::headline_effect::spa_headline_beta(
            major_u,
            major_spa.chi_square(),
            (1.0 / major_info).sqrt(),
        ));
        assert!(
            minor_beta * major_beta < 0.0,
            "ALT-aligned betas must have opposite signs: minor={minor_beta}, major={major_beta}"
        );
        assert!(
            (minor_beta.abs() - major_beta.abs()).abs() < 1e-4,
            "ALT-aligned |beta| drifted: minor={minor_beta}, major={major_beta}"
        );
    }

    /// ALT-major, rare REF homozygotes, covariate that is not the genotype
    /// mean. The background residual stays `O(MAC / N)`. A walk that leaves
    /// the rare REF homozygotes in that background disagrees with the
    /// minor-coded full CGF.
    #[test]
    fn alt_major_rare_ref_homozygotes_match_minor_coded_full_cgf() {
        let n = 400;
        let mu = 0.16;
        let rare = 5;
        let projection_bitmap = Bitmap::from_range(0..n as u32);
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let gate_is_full = cohort.nonzero_weight_gate_is_full(&projection_bitmap);
        let residuals: Vec<f64> = (0..n)
            .map(|i| {
                if !(1..rare).contains(&i) {
                    1.0 - mu
                } else {
                    -mu
                }
            })
            .collect();
        let x: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64).collect();
        let weight = mu * (1.0 - mu);
        let xtwx: f64 = x.iter().map(|xi| weight * xi * xi).sum();
        let xtr: f64 = x
            .iter()
            .zip(residuals.iter())
            .map(|(xi, residual)| xi * residual)
            .sum();
        let mut cases = Bitmap::from_range(rare as u32..n as u32);
        cases.add(0);
        let residuals = Array1::from_vec(residuals);
        let projection_on = |sample_indices: Vec<usize>| {
            let design = ProjectionDesign::for_test(
                Array2::from_shape_vec((n, 1), x.clone()).unwrap(),
                sample_indices,
            );
            PrecomputedProjection {
                projection_samples_bitmap: design
                    .sample_indices()
                    .iter()
                    .map(|&master| master as u32)
                    .collect(),
                design,
                residuals: residuals.clone(),
                weights: Array1::from_elem(n, weight),
                inv_xtwx: Array2::from_elem((1, 1), 1.0 / xtwx),
                xtr: Array1::from_elem(1, xtr),
                n_samples: n,
                nonzero_weight_mask: projection_bitmap.clone(),
                gate_is_full,
                cohort: cohort.clone(),
                phenotype_cases: cases.clone(),
                firth: Err(
                    crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed,
                ),
                harmonization_coding: HarmonizationCoding::new(
                    DatasetGenotypeCoding::STANDARD,
                    n as u32,
                ),
            }
        };
        let projection = projection_on((0..n).collect());
        let major_variant = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:G:A".to_string(),
            Bitmap::new(),
            Bitmap::from_range(rare as u32..n as u32),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let (mut scratch, score_u, information) = production_score(&major_variant, &projection);
        let assembled = assemble_spa_from_carrier(
            &mut scratch,
            &projection.projection_samples_bitmap,
            &projection,
            score_u,
            information,
        );
        let alpha = scratch.alpha[0];
        // Buffer holds h' = 2 − Xα, and the rare dosage is 2, so the residual
        // is Xα. The five rare REF homozygotes are the only exact carriers.
        let expected_rare = x[0] * alpha;
        let carriers: Vec<f64> = assembled
            .fast
            .c
            .iter()
            .map(|c| c * information.sqrt())
            .collect();
        assert_eq!(
            carriers.len(),
            rare,
            "exact carrier count {}",
            carriers.len()
        );
        assert!(
            carriers
                .iter()
                .any(|residual| (residual - expected_rare).abs() < 1e-4),
            "rare residual {expected_rare} missing from {carriers:?}"
        );
        // A het stays dosage 1 under g' = 2 − g. A gapped master id must map
        // to its own residual; an identity map would hide an off-by-one.
        let masters: Vec<usize> = (0..n).map(|i| 2 + i * 3).collect();
        let gapped = projection_on(masters.clone());
        let het_master = masters[rare] as u32;
        // ALT-major: the rare REF homozygotes are absent from the ALT bitmap,
        // so the complement inside the gapped universe is those master ids.
        let common_masters: Vec<u32> = masters[rare + 1..]
            .iter()
            .map(|master| *master as u32)
            .collect();
        let mut gapped_scratch =
            scratch_with_carriers([het_master], common_masters.iter().copied(), [], alpha);
        let gapped_assembly = assemble_spa_from_carrier(
            &mut gapped_scratch,
            &gapped.projection_samples_bitmap,
            &gapped,
            score_u,
            information,
        );
        let expected_het = x[rare] * alpha - 1.0;
        let gapped_residuals: Vec<f64> = gapped_assembly
            .fast
            .c
            .iter()
            .map(|c| c * information.sqrt())
            .collect();
        assert!(
            gapped_residuals
                .iter()
                .any(|residual| (residual - expected_het).abs() < 1e-4),
            "het residual {expected_het} missing from {gapped_residuals:?}"
        );
        assert!(
            gapped_residuals
                .iter()
                .any(|residual| (residual - expected_rare).abs() < 1e-4),
            "gapped rare residual {expected_rare} missing from {gapped_residuals:?}"
        );
        // A missing call is imputed at the minor-coded mean, 2 − mean, and
        // stays in the exact set. Mean just above 1 makes that dosage small
        // but not zero.
        let mut with_missing = scratch_with_carriers([], rare as u32..n as u32, [3], 0.0);
        with_missing.store_alpha(&[alpha]);
        let missing_assembly = assemble_spa_from_carrier(
            &mut with_missing,
            &projection.projection_samples_bitmap,
            &projection,
            score_u,
            information,
        );
        let mean =
            super::shared::compute_mean_genotype_from_counts((n - rare) as f64, 0.0, 1.0, n as f64);
        let expected_missing = (2.0 - mean) - (2.0 - x[3] * alpha);
        let missing_residuals: Vec<f64> = missing_assembly
            .fast
            .c
            .iter()
            .map(|c| c * information.sqrt())
            .collect();
        assert!(
            missing_residuals
                .iter()
                .any(|residual| (residual - expected_missing).abs() < 1e-4),
            "imputed missing residual {expected_missing} missing from {missing_residuals:?}"
        );

        let result = crate::spa::run_spa(
            assembled.score_u,
            information,
            &assembled.input,
            &assembled.fast,
            &SpaConfig {
                tol: 1e-10,
                max_iter: 1000,
            },
        );
        assert!(
            result.is_ok(),
            "minor-coded SPA rejected the score-path statistic {score_u}: {result:?}"
        );
    }

    #[test]
    fn allele_recode_negates_support_around_the_same_projection() {
        // g' = 2 − g moves the ALT homozygotes onto the reference bitmap's
        // complement and the reference homozygotes onto the ALT bitmap.
        // h' = 2 − h then gives r' = −r, so the center and both limits negate.
        // A raw-dosage center does not.
        let h = H;
        let mut forward = homozygote_scratch(h);
        let mut recoded = issue_scratch([], N_HOM as u32..N as u32, [], 2.0 - h);
        let projection = issue_1101_projection();
        let (center, low, high) = assembled(&mut forward, &projection);
        let (recoded_center, recoded_low, recoded_high) = assembled(&mut recoded, &projection);

        assert!(
            (recoded_center + center).abs() < 1e-9,
            "recode center {recoded_center} is not the negation of {center}"
        );
        assert!((recoded_low + high).abs() < 1e-9);
        assert!((recoded_high + low).abs() < 1e-9);

        let forward_g = |i: usize| if i < N_HOM { 2.0 } else { 0.0 };
        let recoded_g = |i: usize| 2.0 - forward_g(i);
        assert_production_spa_accepts(&projection, &mut forward, forward_g, |_| h);
        assert_production_spa_accepts(&projection, &mut recoded, recoded_g, |_| 2.0 - h);
    }

    #[test]
    fn het_hom_and_imputed_missing_each_match_the_dense_center() {
        let h = 0.4;
        let cases = [
            (
                issue_scratch(0..40, [], [], h),
                (|i: usize| if i < 40 { 1.0 } else { 0.0 }) as fn(usize) -> f64,
            ),
            (
                issue_scratch([], 0..40, [], h),
                (|i: usize| if i < 40 { 2.0 } else { 0.0 }) as fn(usize) -> f64,
            ),
        ];
        for (mut scratch, g) in cases {
            assert_center_matches_dense(g, h, &mut scratch);
        }

        // 10 observed homs and 985 observed refs → mean dosage 20/995.
        // The 5 missing samples are imputed at that mean; missing is excluded
        // from the denominator.
        let mean = 20.0 / 995.0;
        let mut missing = issue_scratch([], 0..10, 990..995, h);
        let g = |i: usize| {
            if i < 10 {
                2.0
            } else if (990..995).contains(&i) {
                mean
            } else {
                0.0
            }
        };
        assert_center_matches_dense(&g, h, &mut missing);
        let projection = issue_1101_projection();
        assert_production_spa_accepts(&projection, &mut missing, g, |_| h);
    }

    #[test]
    fn per_sample_covariate_projection_preserves_dense_center() {
        let mut projection = issue_1101_projection();
        // All-positive covariate rows keep Σ_carriers hᵢμᵢ from cancelling.
        // An alternating column sums to ~0 over a balanced carrier set, so a
        // raw-dosage center would still match the dense center.
        let x: Vec<f64> = (0..N).map(|i| 1.0 + (i % 5) as f64).collect();
        projection.design = ProjectionDesign::for_test(
            Array2::from_shape_vec((N, 1), x.clone()).unwrap(),
            projection.design.sample_indices().to_vec(),
        );
        let alpha = 0.5;
        let h = |i: usize| x[i] * alpha;
        let g = |i: usize| {
            if i < 30 {
                1.0
            } else if i < 50 {
                2.0
            } else {
                0.0
            }
        };

        let mut scratch = issue_scratch(0..30, 30..50, [], alpha);
        let (center, low, high) = assembled(&mut scratch, &projection);
        let (dense, dense_low, dense_high) = dense_center(g, h, |_| MU);
        assert!((center - dense).abs() < 1e-8, "{center} != {dense}");
        assert!((low - dense_low).abs() < 1e-8 && (high - dense_high).abs() < 1e-8);
        assert_production_spa_accepts(&projection, &mut scratch, g, h);
    }

    #[test]
    fn two_covariate_residualization_matches_per_sample_mu() {
        let mut projection = issue_1101_projection();
        let mut x = Vec::with_capacity(N * 2);
        for i in 0..N {
            x.push(1.0);
            x.push((i % 7) as f64);
        }
        projection.design = ProjectionDesign::for_test(
            Array2::from_shape_vec((N, 2), x.clone()).unwrap(),
            projection.design.sample_indices().to_vec(),
        );
        let residuals: Vec<f64> = (0..N)
            .map(|i| {
                let mu = 0.05 + (i % 11) as f64 * 0.08;
                if i < N_CASES {
                    1.0 - mu
                } else {
                    -mu
                }
            })
            .collect();
        projection.residuals = Array1::from_vec(residuals);
        let weights: Vec<f64> = (0..N)
            .map(|i| {
                let mu = 0.05 + (i % 11) as f64 * 0.08;
                mu * (1.0 - mu)
            })
            .collect();
        projection.weights = Array1::from_vec(weights);
        let alpha = [0.3, -0.15];
        let h = |i: usize| alpha[0] * x[2 * i] + alpha[1] * x[2 * i + 1];
        let mu = |i: usize| phat_from_residual(projection.residuals[i]);
        let g = |i: usize| {
            if i < 25 {
                1.0
            } else if i < 60 {
                2.0
            } else {
                0.0
            }
        };
        let mut scratch = issue_scratch(0..25, 25..60, [], 0.0);
        scratch.store_alpha(&alpha);

        let (center, low, high) = assembled(&mut scratch, &projection);
        let (dense, dense_low, dense_high) = dense_center(&g, &h, &mu);
        assert!((center - dense).abs() < 1e-8, "{center} != {dense}");
        assert!((low - dense_low).abs() < 1e-8 && (high - dense_high).abs() < 1e-8);
        assert_production_spa_accepts(&projection, &mut scratch, g, h);
    }

    #[test]
    fn score_path_alpha_keeps_an_attainable_score_inside_spa_support() {
        // Gapped master ids exercise the carrier loop's master→local map.
        // Identity maps hide an off-by-one that drops a carrier or reads the
        // wrong residual row.
        let masters: Vec<usize> = (0..N).map(gapped_master).collect();
        let mut projection = issue_1101_projection();
        let x: Vec<f64> = (0..N).map(|i| 1.0 + (i % 4) as f64).collect();
        let weight = MU * (1.0 - MU);
        let xtwx: f64 = x.iter().map(|xi| weight * xi * xi).sum();
        let xtr: f64 = x
            .iter()
            .zip(projection.residuals.iter())
            .map(|(xi, residual)| xi * residual)
            .sum();
        projection.design = ProjectionDesign::for_test(
            Array2::from_shape_vec((N, 1), x.clone()).unwrap(),
            masters.clone(),
        );
        projection.inv_xtwx = Array2::from_elem((1, 1), 1.0 / xtwx);
        projection.xtr = Array1::from_elem(1, xtr);

        let hom_masters: Vec<u32> = masters[..40].iter().map(|master| *master as u32).collect();
        let het_masters: Vec<u32> = masters[40..70]
            .iter()
            .map(|master| *master as u32)
            .collect();
        let variant = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            Bitmap::of(&het_masters),
            Bitmap::of(&hom_masters),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let mut scratch = BinaryRegressionScratch::default();
        let timing = super::shared::SampleSetTestTimingAccumulator::default();
        let (score_u, information, _, _, _, _, _) =
            super::score_path::compute_carrier_score_with_scratch(
                &variant,
                false,
                &projection.projection_samples_bitmap,
                &projection,
                &mut scratch,
                &timing,
            );
        let (center, low, high) = assembled(&mut scratch, &projection);
        let h = |i: usize| x[i] * scratch.alpha[0];
        let g = |i: usize| {
            if masters[i] < masters[40] {
                2.0
            } else if masters[i] < masters[70] {
                1.0
            } else {
                0.0
            }
        };
        let (dense, _, _) = dense_center(&g, h, |_| MU);
        assert!(
            (center - dense).abs() < 1e-6,
            "score-path center {center} != dense {dense}"
        );
        assert!(
            low < score_u && score_u < high,
            "score-path U={score_u} fell outside SPA support ({low}, {high})"
        );
        let result = run_spa_correction(
            &mut scratch,
            &projection.projection_samples_bitmap,
            &projection,
            score_u,
            information,
        );
        assert!(
            result.is_ok(),
            "SPA rejected the score path's own statistic {score_u}: {result:?}"
        );
    }

    #[test]
    fn out_of_support_score_is_still_rejected() {
        let mut scratch = homozygote_scratch(H);
        let projection = issue_1101_projection();
        let (_, low, high) = assembled(&mut scratch, &projection);
        // This scratch is ALT-major (980 of 1_000). The solver negates the
        // caller's score, so the rejected ALT scores are the negated minor
        // support, one step further out.
        for outside in [-high, -low, -high - 1.0, -low + 1.0] {
            let err = run_spa_correction(
                &mut scratch,
                &projection.projection_samples_bitmap,
                &projection,
                outside,
                1.0,
            )
            .expect_err("a score on or past the corrected support must still fail");
            assert!(
                matches!(err, SpaFailure::SolvabilityBoundViolation),
                "score {outside} against minor support ({low}, {high}) returned {err:?}"
            );
        }
    }

    /// The all-controls phenotype, through the production carrier
    /// walk. Samples 0..5 are controls; everyone else is a case.
    ///
    /// `compute_carrier_score_with_scratch` residualizes, so the caller score
    /// is about ±10, not the issue's raw intercept score ±1.6. That raw score
    /// is a different statistic. This test runs SPA on the score the assembly
    /// solved. The issue's 0.329107940174 row stays a hand-built negative
    /// control (`dosage != 0` on the major coding).
    fn all_controls_projection() -> PrecomputedProjection {
        let n = REVERSAL_N;
        let mu = REVERSAL_MU;
        let projection_bitmap = Bitmap::from_range(0..n as u32);
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let gate_is_full = cohort.nonzero_weight_gate_is_full(&projection_bitmap);
        let residuals: Vec<f64> = (0..n)
            .map(|i| {
                if i < REVERSAL_RARE_HOMS {
                    -mu
                } else {
                    1.0 - mu
                }
            })
            .collect();
        let weight = mu * (1.0 - mu);
        let xtwx = n as f64 * weight;
        let xtr = residuals.iter().sum::<f64>();
        PrecomputedProjection {
            design: ProjectionDesign::for_test(Array2::from_elem((n, 1), 1.0), (0..n).collect()),
            residuals: Array1::from_vec(residuals),
            weights: Array1::from_elem(n, weight),
            inv_xtwx: Array2::from_elem((1, 1), 1.0 / xtwx),
            xtr: Array1::from_elem(1, xtr),
            n_samples: n,
            projection_samples_bitmap: projection_bitmap.clone(),
            nonzero_weight_mask: projection_bitmap,
            gate_is_full,
            cohort,
            phenotype_cases: Bitmap::from_range(REVERSAL_RARE_HOMS as u32..n as u32),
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
    fn issue_1160_all_controls_production_walk_matches_published_table() {
        let projection = all_controls_projection();
        let minor_variant = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            Bitmap::new(),
            Bitmap::from_range(0..REVERSAL_RARE_HOMS as u32),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let major_variant = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:G:A".to_string(),
            Bitmap::new(),
            Bitmap::from_range(REVERSAL_RARE_HOMS as u32..REVERSAL_N as u32),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let (mut minor, minor_u, minor_info) = production_score(&minor_variant, &projection);
        let (mut major, major_u, major_info) = production_score(&major_variant, &projection);
        // Residualized intercept score. The issue's raw ±1.6 is a different
        // statistic and is not what this walk solves.
        assert!(
            minor_u < -1.0 && major_u > 1.0,
            "all-controls caller scores must point at opposite ALT alleles: minor={minor_u}, major={major_u}"
        );
        assert!(
            (minor_u + major_u).abs() < 1e-4,
            "allele-reversed caller scores must negate: minor={minor_u}, major={major_u}"
        );

        let mut minor_assembly = assemble_spa_from_carrier(
            &mut minor,
            &projection.projection_samples_bitmap,
            &projection,
            minor_u,
            minor_info,
        );
        assert!(
            !minor_assembly.recoded_to_minor,
            "minor coding must not recode"
        );
        assert_eq!(
            minor_assembly.fast.c.len(),
            REVERSAL_RARE_HOMS,
            "minor exact carriers must be the five rare ALT homozygotes"
        );
        assert!(
            (minor_assembly.score_u - minor_u).abs() < 1e-9,
            "minor assembly score {} is not the caller score {minor_u}",
            minor_assembly.score_u
        );
        minor_assembly.config.tol = 1e-10;
        minor_assembly.config.max_iter = 1000;
        // Residualized all-controls score sits on the support edge. Production
        // declines with quasi-separation before a p-value exists. The issue's
        // 0.8877 row used the raw intercept score ±1.6, which this walk does
        // not compute. A walk that backgrounds the rare homozygotes moves
        // that edge and can emit a p-value here.
        let minor_result = run_spa(
            minor_assembly.score_u,
            minor_info,
            &minor_assembly.input,
            &minor_assembly.fast,
            &minor_assembly.config,
        );
        assert!(
            matches!(minor_result, Err(SpaFailure::QuasiCompleteSeparation)),
            "minor all-controls residualized score must be declined, got {minor_result:?}"
        );

        let mut major_assembly = assemble_spa_from_carrier(
            &mut major,
            &projection.projection_samples_bitmap,
            &projection,
            major_u,
            major_info,
        );
        assert!(
            major_assembly.recoded_to_minor,
            "ALT-major coding must recode to the rare allele"
        );
        assert_eq!(
            major_assembly.fast.c.len(),
            REVERSAL_RARE_HOMS,
            "major exact carriers must be the five rare REF homozygotes, not the common ALT homozygotes"
        );
        assert!(
            (major_assembly.score_u + major_u).abs() < 1e-9,
            "major assembly score {} is not the negation of caller ALT score {major_u}",
            major_assembly.score_u
        );
        major_assembly.config.tol = 1e-10;
        major_assembly.config.max_iter = 1000;
        let major_result = run_spa(
            major_assembly.score_u,
            major_info,
            &major_assembly.input,
            &major_assembly.fast,
            &major_assembly.config,
        );
        assert!(
            matches!(major_result, Err(SpaFailure::QuasiCompleteSeparation)),
            "major all-controls residualized score must be declined the same way, got {major_result:?}"
        );
        // Same edge, opposite caller score. A dropped negation puts the
        // major score on the other side of the support and the failure kind
        // changes, or a p-value appears.
        assert!(
            (minor_assembly.score_u - major_assembly.score_u).abs() < 1e-6,
            "solved scores must share the minor-allele orientation: minor={}, major={}",
            minor_assembly.score_u,
            major_assembly.score_u
        );

        // Pre-fix partition, built inline: `dosage != 0` on the major coding
        // puts the five rare REF homozygotes in the quadratic background.
        // This pins the issue's published bug row. It does not call production.
        let n = REVERSAL_N;
        let mu = REVERSAL_MU;
        let g: Vec<f64> = (0..n).map(|i| if i < 5 { 0.0 } else { 2.0 }).collect();
        let mean = g.iter().sum::<f64>() / n as f64;
        let r: Vec<f64> = g.iter().map(|dosage| dosage - mean).collect();
        let variance = mu * (1.0 - mu) * r.iter().map(|residual| residual * residual).sum::<f64>();
        let (mut exact, mut probabilities) = (Vec::new(), Vec::new());
        let (mut b, mut d) = (0.0, 0.0);
        for (&dosage, &residual) in g.iter().zip(&r) {
            if dosage != 0.0 {
                exact.push(residual);
                probabilities.push(mu);
                d += residual * mu;
            } else {
                b += residual * residual * mu * (1.0 - mu);
            }
        }
        let bug_bounds = SpaBoundsInput {
            val_a: r.iter().sum::<f64>() * mu,
            val_c: variance.sqrt(),
            gmod: r,
        };
        let bug_fast =
            FastSpaCarriers::from_carriers(&exact, &probabilities, b, d, variance.sqrt());
        let bug_p = run_spa(
            1.6,
            variance,
            &bug_bounds,
            &bug_fast,
            &SpaConfig {
                tol: 1e-10,
                max_iter: 1000,
            },
        )
        .expect("pre-fix major partition must still converge")
        .p_value();
        assert!(
            (bug_p - 0.329107940174).abs() < 1e-12,
            "pre-fix dosage != 0 partition left the published bug row: {bug_p}"
        );
        assert!(
            (bug_p - 0.887677328410).abs() > 0.1,
            "pre-fix bug row {bug_p} collapsed onto the issue's minor-allele row"
        );
    }

    /// Tiny intercept projection for the mean-dosage branch tests. Residuals
    /// are all positive so `phat_from_residual` is defined; SPA is not run.
    fn mean_boundary_projection(n: usize) -> PrecomputedProjection {
        let projection_bitmap = Bitmap::from_range(0..n as u32);
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let gate_is_full = cohort.nonzero_weight_gate_is_full(&projection_bitmap);
        let residuals = vec![0.5; n];
        let weight = 0.25;
        let xtwx = n as f64 * weight;
        let xtr = residuals.iter().sum::<f64>();
        PrecomputedProjection {
            design: ProjectionDesign::for_test(Array2::from_elem((n, 1), 1.0), (0..n).collect()),
            residuals: Array1::from_vec(residuals),
            weights: Array1::from_elem(n, weight),
            inv_xtwx: Array2::from_elem((1, 1), 1.0 / xtwx),
            xtr: Array1::from_elem(1, xtr),
            n_samples: n,
            projection_samples_bitmap: projection_bitmap.clone(),
            nonzero_weight_mask: projection_bitmap,
            gate_is_full,
            cohort,
            phenotype_cases: Bitmap::from_range(0..n as u32),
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
    fn mean_dosage_exactly_one_does_not_recode() {
        // Missing is excluded from the denominator, so one missing call on
        // N=4 with allele count 4 yields mean 4/3, not 1. Equality is the
        // no-missing balanced design: two ALT homs, mean 4/4 = 1.
        let n = 4;
        let n_hom = 2.0;
        let n_het = 0.0;
        let n_missing = 0.0;
        let mean =
            super::shared::compute_mean_genotype_from_counts(n_hom, n_het, n_missing, n as f64);
        assert!(
            (mean - 1.0).abs() < 1e-15,
            "fixture mean {mean} is not exactly 1"
        );
        let with_missing =
            super::shared::compute_mean_genotype_from_counts(1.0, 2.0, 1.0, n as f64);
        assert!(
            (with_missing - 1.0).abs() > 1e-9,
            "a missing call must not be used for the equality case"
        );
        let projection = mean_boundary_projection(n);
        let caller_score = 3.5;
        let mut scratch = scratch_with_carriers([], [0, 1], [], 0.0);
        let assembled = assemble_spa_from_carrier(
            &mut scratch,
            &projection.projection_samples_bitmap,
            &projection,
            caller_score,
            1.0,
        );
        assert!(!assembled.recoded_to_minor);
        assert!(
            (assembled.score_u - caller_score).abs() < 1e-9,
            "unflipped score {} left caller {caller_score}",
            assembled.score_u
        );
        // Unflipped rule: n_het + n_hom + n_missing.
        assert_eq!(assembled.fast.c.len(), 0 + 2 + 0);
    }

    #[test]
    fn mean_dosage_just_above_one_recodes_to_rare_allele() {
        // N=4: two ALT homs and one het, one REF hom. Allele count 5, mean 1.25.
        // No missing call: a missing dosage would change the mean.
        let n = 4;
        let mean = super::shared::compute_mean_genotype_from_counts(2.0, 1.0, 0.0, n as f64);
        assert!(
            mean > 1.0 && (mean - 1.25).abs() < 1e-15,
            "fixture mean {mean} is not just above 1"
        );
        let projection = mean_boundary_projection(n);
        let caller_score = 3.5;
        let mut scratch = scratch_with_carriers([2], [0, 1], [], 0.0);
        let assembled = assemble_spa_from_carrier(
            &mut scratch,
            &projection.projection_samples_bitmap,
            &projection,
            caller_score,
            1.0,
        );
        assert!(assembled.recoded_to_minor);
        assert!(
            (assembled.score_u + caller_score).abs() < 1e-9,
            "recoded score {} is not the negation of {caller_score}",
            assembled.score_u
        );
        // Rare-allele carriers: the one REF hom plus the het (dosage 1 either way).
        assert_eq!(assembled.fast.c.len(), 2);
    }
}
