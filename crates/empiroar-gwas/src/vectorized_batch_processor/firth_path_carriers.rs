use super::*;

/// Dense Firth on a stored-ALT genotype, for tests that compare a dispatched
/// sparse beta against the same dosage.
#[cfg(test)]
pub(crate) fn dense_fit_on_stored_alt(
    variant: &ETXRoaringGenotype,
    phenotype: &PhenotypeBitmap,
    projection: &PrecomputedProjection,
    firth_offset: &Array1<f64>,
) -> Result<crate::firth::FirthStatistics, String> {
    use crate::firth::{FirthConfig, FirthSolver};
    let mut scratch = FirthCarrierScratch::default();
    build_dense_residualized_inputs(variant, phenotype, projection, firth_offset, &mut scratch)?;
    FirthSolver::new()
        .fit_snp_from_carriers(
            &scratch.carrier_g,
            &scratch.carrier_y,
            &scratch.carrier_offset,
            scratch.dense_dev_non_carriers,
            &FirthConfig::default(),
        )
        .ok_or_else(|| "dense Firth fit did not converge".to_string())
}

/// Restore the stored-ALT effect after a rare-allele sparse fit.
///
/// The carrier walk fitted `g' = 2 - g` when `fitted_minor_allele` is set.
/// SE, chi-square, and p are sign-invariant. Odds ratio is `exp(beta)`, so
/// it inverts with the sign, including the `0` / `+inf` saturation pair.
/// A non-converged row is left unchanged: its beta is not an effect.
#[inline]
pub(crate) fn restore_stored_alt_effect(
    result: &mut crate::streaming_firth::StreamingFirthResult,
    fitted_minor_allele: bool,
) {
    if !fitted_minor_allele || !result.converged {
        return;
    }
    result.beta = -result.beta;
    result.odds_ratio = if result.odds_ratio == 0.0 {
        f64::INFINITY
    } else if result.odds_ratio.is_infinite() {
        0.0
    } else {
        1.0 / result.odds_ratio
    };
}

#[inline]
pub(crate) fn use_sparse_firth_carrier_path(
    minor_allele_count: u64,
    sparse_mac_threshold: u64,
) -> bool {
    minor_allele_count < sparse_mac_threshold
}

#[inline]
pub(crate) fn minor_allele_count_in_projection(
    variant: &ETXRoaringGenotype,
    projection: &PrecomputedProjection,
) -> u64 {
    let regression_bitmap = &projection.nonzero_weight_mask;
    let n_alt_hom = variant.encoded_homs.and_cardinality(regression_bitmap);
    let n_het = variant.hets.and_cardinality(regression_bitmap);
    let n_missing = variant.missings.and_cardinality(regression_bitmap);
    let n_samples = regression_bitmap.cardinality();
    let n_non_missing = n_samples.saturating_sub(n_missing);
    let alt_alleles = n_het + (n_alt_hom << 1);
    let ref_alleles = (n_non_missing << 1).saturating_sub(alt_alleles);
    alt_alleles.min(ref_alleles)
}

/// Compute the Firth-null moments over the score-path regression rows,
/// evaluated at the Firth null offset. These variant-independent sums let
/// the sparse carrier solver recover the non-carrier contributions to the
/// residualized fit in `O(carriers)` rather than `O(N)` per variant.
///
/// A projection row whose logistic weight is below the usable floor is not
/// in the carrier walk or the dense residualization. Leaving it in these
/// sums would count it as dosage-0 background. `gate_is_full` means every
/// row is in the mask, so the per-row probe is skipped.
pub(crate) fn compute_firth_null_moments(
    projection: &PrecomputedProjection,
    firth_offset_subset: &Array1<f64>,
) -> crate::firth::sparse_carrier::FirthNullMoments {
    use crate::firth::sparse_carrier::FirthNullMoments;
    let design = &projection.design;
    let sample_indices = design.sample_indices();
    let n = sample_indices.len();
    let p = design.n_covars();
    let regression_bitmap = &projection.nonzero_weight_mask;

    let mut sum_x = Array1::<f64>::zeros(p);
    let mut c0 = Array2::<f64>::zeros((p, p));
    let mut v_w0x = Array1::<f64>::zeros(p);
    let mut v_xymp = Array1::<f64>::zeros(p);
    let (mut s_w0, mut s_ymp, mut s_dev0) = (0.0, 0.0, 0.0);
    let mut n_regression = 0usize;

    debug_assert_eq!(firth_offset_subset.len(), n);
    let rows = design.rows().chunks_exact(p);
    for ((row, &master_idx), &offset) in rows.zip(sample_indices).zip(firth_offset_subset) {
        if !projection.gate_is_full && !regression_bitmap.contains(master_idx as u32) {
            continue;
        }
        n_regression += 1;
        let pi0 = 1.0 / (1.0 + (-offset).exp());
        let w0 = pi0 * (1.0 - pi0);
        let y = if projection.phenotype_cases.contains(master_idx as u32) {
            1.0
        } else {
            0.0
        };
        let ymp = y - pi0;
        s_w0 += w0;
        s_ymp += ymp;
        s_dev0 += sample_deviance(y, pi0);

        for (a, &xa) in row.iter().enumerate() {
            sum_x[a] += xa;
            v_w0x[a] += w0 * xa;
            v_xymp[a] += ymp * xa;
            let c0_row = c0.row_mut(a).into_slice().expect("c0 row contiguous");
            let c0_row = &mut c0_row[..p];
            for (c0_ab, &xb) in c0_row.iter_mut().zip(row) {
                *c0_ab += w0 * xa * xb;
            }
        }
    }

    FirthNullMoments {
        n_samples: n_regression as f64,
        sum_x,
        c0,
        v_w0x,
        s_w0,
        v_xymp,
        s_ymp,
        s_dev0,
    }
}

/// Collect the rare-allele carriers and their covariate rows for the sparse
/// Firth solver.
///
/// The sparse solver computes the carrier set exactly and linearizes the
/// `g = 0` background via the precomputed [`FirthNullMoments`]. That split is
/// accurate only when the carrier set is the rare one: the linearization
/// error is `O((beta * g_resid)^2)` and the background residual `g_resid`
/// scales with the carrier allele frequency.
///
/// The caller passes stored ALT ([`StoredAltGenotype`]). The builder decides
/// rare vs common from those bitmaps and does not re-read orientation flags.
/// When mean dosage on the projection is above 1, ALT is major, so the rare
/// carriers are the REF homozygotes (`dosage 2` on `g' = 2 - g`) plus the
/// hets (`dosage 1`). Missings are imputed to `2 - mean`.
/// `scratch.fitted_minor_allele` records that the walk used `g'`, and the
/// caller negates beta once. The complement lives in scratch and is not
/// handed to score or SPA.
///
/// Pushes per carrier into `scratch`: minor-coded genotype, phenotype, Firth
/// offset, covariate row (row-major), and the logistic-null IRLS weight
/// backing the residualization projection.
pub(crate) fn build_sparse_carrier_inputs(
    variant: StoredAltGenotype<'_>,
    projection: &PrecomputedProjection,
    firth_offset_subset: &Array1<f64>,
    scratch: &mut FirthCarrierScratch,
) -> Result<(), String> {
    let variant = variant.genotype();
    let n_samples = projection.design.sample_indices().len();
    let n_covars = projection.design.n_covars();
    scratch.ensure_sizes(n_samples, n_covars);

    // Nonzero-weight mask, not SPA's tested cohort. Counting the wider
    // projection can paint a gated sample as a rare REF hom. The orientation
    // helper is the same one SPA calls. Beta negation stays with the caller.
    let regression_bitmap = &projection.nonzero_weight_mask;

    let master_to_projection = projection.design.master_to_projection();
    let weights = projection
        .weights
        .as_slice()
        .expect("weights should be contiguous");

    // Hom indices land in scratch before the push so the bitmap borrow ends.
    let orientation = empiroar_core::genotype_orientation::rare_allele_orientation_into(
        &mut scratch.rare_homs,
        &variant.hets,
        &variant.encoded_homs,
        &variant.missings,
        regression_bitmap,
    );
    scratch.fitted_minor_allele = orientation.alt_is_major;
    let hom_dosage = orientation.hom_dosage;
    let missing_dosage = orientation.missing_dosage;
    scratch.rare_hom_indices.clear();
    scratch.rare_hom_indices.extend(scratch.rare_homs.iter());

    let carriers = SparseCarrierSource {
        projection,
        regression_bitmap,
        firth_offset_subset,
        master_to_projection,
        weights,
        covariate_rows: projection.design.rows(),
        n_covars,
    };
    carriers.push_all(variant.hets.iter(), 1.0, scratch);
    for i in 0..scratch.rare_hom_indices.len() {
        let master_u32 = scratch.rare_hom_indices[i];
        if !regression_bitmap.contains(master_u32) {
            continue;
        }
        carriers.push(master_u32 as usize, hom_dosage, scratch);
    }
    if missing_dosage.abs() > 1e-12 {
        carriers.push_all(variant.missings.iter(), missing_dosage, scratch);
    }
    Ok(())
}

/// What a sparse carrier push reads.
struct SparseCarrierSource<'a> {
    projection: &'a PrecomputedProjection,
    regression_bitmap: &'a Bitmap,
    firth_offset_subset: &'a Array1<f64>,
    master_to_projection: &'a [u32],
    weights: &'a [f64],
    /// Row-major, indexed by projection position.
    covariate_rows: &'a [f64],
    n_covars: usize,
}

impl SparseCarrierSource<'_> {
    fn push_all(
        &self,
        indices: impl Iterator<Item = u32>,
        g_raw: f64,
        scratch: &mut FirthCarrierScratch,
    ) {
        for master_u32 in indices {
            if !self.regression_bitmap.contains(master_u32) {
                continue;
            }
            self.push(master_u32 as usize, g_raw, scratch);
        }
    }

    fn push(&self, master_idx: usize, g_raw: f64, scratch: &mut FirthCarrierScratch) {
        if g_raw.abs() <= 1e-12 || master_idx >= self.master_to_projection.len() {
            return;
        }
        let dense = self.master_to_projection[master_idx];
        if dense == NOT_IN_PROJECTION || dense as usize >= self.firth_offset_subset.len() {
            return;
        }
        let dense = dense as usize;

        let y = if self.projection.phenotype_cases.contains(master_idx as u32) {
            1.0
        } else {
            0.0
        };
        let offset = self.firth_offset_subset[dense];

        scratch.carrier_g.push(g_raw);
        scratch.carrier_y.push(y);
        scratch.carrier_offset.push(offset);
        scratch.carrier_w0.push(self.weights[dense]);
        let row_start = dense * self.n_covars;
        scratch
            .carrier_x
            .extend_from_slice(&self.covariate_rows[row_start..row_start + self.n_covars]);
    }
}
