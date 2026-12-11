use super::*;

pub(crate) fn build_dense_residualized_inputs(
    variant: &ETXRoaringGenotype,
    phenotype: &PhenotypeBitmap,
    projection: &PrecomputedProjection,
    firth_offset_subset: &Array1<f64>,
    scratch: &mut FirthCarrierScratch,
) -> Result<(), String> {
    let design = &projection.design;
    let projection_indices = design.sample_indices();
    let n_samples = projection_indices.len();
    let n_covars = design.n_covars();
    scratch.ensure_sizes(n_samples, n_covars);
    scratch.raw_genotype.fill(0.0);

    // Same universe the score path regresses on. The projection bitmap can
    // still contain a sample whose logistic weight is below the usable floor.
    let regression_bitmap = &projection.nonzero_weight_mask;
    let n_alt_hom = variant.encoded_homs.and_cardinality(regression_bitmap) as f64;
    let n_het = variant.hets.and_cardinality(regression_bitmap) as f64;
    let n_missing = variant.missings.and_cardinality(regression_bitmap) as usize;
    let mean_genotype = super::shared::compute_mean_genotype_from_counts(
        n_alt_hom,
        n_het,
        n_missing as f64,
        regression_bitmap.cardinality() as f64,
    );

    let master_to_projection = design.master_to_projection();
    let covariate_rows = design.rows();
    let weights = projection
        .weights
        .as_slice()
        .expect("weights should be contiguous");

    // When the weight gate covers the projection, a variant bitmap already
    // inside that projection needs no second copy. A narrower gate still
    // intersects, or a gated sample would enter XtWg and the dosage fill.
    let hets_owned;
    let alternate_homs_owned;
    let missings_owned;
    let hets = if projection.gate_is_full {
        &variant.hets
    } else {
        hets_owned = variant.hets.and(regression_bitmap);
        &hets_owned
    };
    let encoded_homs = if projection.gate_is_full {
        &variant.encoded_homs
    } else {
        alternate_homs_owned = variant.encoded_homs.and(regression_bitmap);
        &alternate_homs_owned
    };
    let missings = if projection.gate_is_full {
        &variant.missings
    } else {
        missings_owned = variant.missings.and(regression_bitmap);
        &missings_owned
    };
    let xtwg = &mut scratch.xtwg[..n_covars];
    VectorizedBatchProcessor::accumulate_bitmap_xtwg(
        &hets,
        master_to_projection,
        weights,
        covariate_rows,
        n_covars,
        1.0,
        xtwg,
    );
    VectorizedBatchProcessor::accumulate_bitmap_xtwg(
        &encoded_homs,
        master_to_projection,
        weights,
        covariate_rows,
        n_covars,
        2.0,
        xtwg,
    );
    if mean_genotype.abs() > 1e-12 {
        VectorizedBatchProcessor::accumulate_bitmap_xtwg(
            &missings,
            master_to_projection,
            weights,
            covariate_rows,
            n_covars,
            mean_genotype,
            xtwg,
        );
    }
    for local_u32 in hets.iter() {
        let local_idx = local_u32 as usize;
        if local_idx >= master_to_projection.len() {
            continue;
        }
        let dense = master_to_projection[local_idx];
        if dense != NOT_IN_PROJECTION {
            scratch.raw_genotype[dense as usize] = 1.0;
        }
    }
    for local_u32 in encoded_homs.iter() {
        let local_idx = local_u32 as usize;
        if local_idx >= master_to_projection.len() {
            continue;
        }
        let dense = master_to_projection[local_idx];
        if dense != NOT_IN_PROJECTION {
            scratch.raw_genotype[dense as usize] = 2.0;
        }
    }
    for local_u32 in missings.iter() {
        let local_idx = local_u32 as usize;
        if local_idx >= master_to_projection.len() {
            continue;
        }
        let dense = master_to_projection[local_idx];
        if dense != NOT_IN_PROJECTION {
            scratch.raw_genotype[dense as usize] = mean_genotype;
        }
    }
    VectorizedBatchProcessor::mat_vec_mul_into(
        &projection.inv_xtwx,
        &scratch.xtwg,
        &mut scratch.a_coeff,
    );

    // Center on the regression mask. A projection row whose logistic weight
    // is below the usable floor stays at dosage 0 and is not in the mean.
    // `gate_is_full` means every projection row is in that mask, so the
    // per-row bitmap probe is skipped.
    let mut g_res_sum = 0.0;
    let mut n_regression = 0usize;
    for i in 0..n_samples {
        if !projection.gate_is_full {
            let master_idx = projection_indices[i] as u32;
            if !regression_bitmap.contains(master_idx) {
                scratch.raw_genotype[i] = 0.0;
                continue;
            }
        }
        n_regression += 1;
        let row_start = i * n_covars;
        let row = &covariate_rows[row_start..row_start + n_covars];
        let row_dot_a = VectorizedBatchProcessor::dot_unrolled(row, &scratch.a_coeff);
        let g_res = scratch.raw_genotype[i] - row_dot_a;
        scratch.raw_genotype[i] = g_res;
        g_res_sum += g_res;
    }
    let g_mean = if n_regression > 0 {
        g_res_sum / n_regression as f64
    } else {
        0.0
    };
    for i in 0..n_samples {
        if projection.gate_is_full || regression_bitmap.contains(projection_indices[i] as u32) {
            scratch.raw_genotype[i] -= g_mean;
        }
    }

    scratch.carrier_g.clear();
    scratch.carrier_y.clear();
    scratch.carrier_offset.clear();
    let mut dev_total_at_zero = 0.0;
    let mut carrier_dev_at_zero = 0.0;
    for (i, &master_idx) in projection_indices.iter().enumerate() {
        if !projection.gate_is_full && !regression_bitmap.contains(master_idx as u32) {
            continue;
        }
        let centered = scratch.raw_genotype[i];
        let y = if phenotype.cases.contains(master_idx as u32) {
            1.0
        } else {
            0.0
        };
        let offset_i = firth_offset_subset[i];
        let pi0 = 1.0 / (1.0 + (-offset_i).exp());
        let dev_i = crate::firth::sample_deviance(y, pi0);
        dev_total_at_zero += dev_i;
        if centered.abs() > 1e-12 {
            scratch.carrier_g.push(centered);
            scratch.carrier_y.push(y);
            scratch.carrier_offset.push(offset_i);
            carrier_dev_at_zero += dev_i;
        }
    }
    scratch.dense_dev_non_carriers = dev_total_at_zero - carrier_dev_at_zero;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{FirthCarrierScratch, PrecomputedProjection};
    use crate::vectorized_batch_processor::assert_reused_scratch_matches_fresh;
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::VariantOrientation;
    use empiroar_core::phenotype::PhenotypeBitmap;
    use ndarray::{Array1, Array2};

    fn bitmap_from_indices(indices: &[u32]) -> Bitmap {
        let mut bitmap = Bitmap::new();
        for idx in indices {
            bitmap.add(*idx);
        }
        bitmap
    }

    /// Two samples on an intercept with null-fit `weights` and zero
    /// residuals.
    fn make_projection(weights: [f64; 2]) -> PrecomputedProjection {
        PrecomputedProjection::for_test(
            Array2::ones((2, 1)),
            vec![0, 1],
            Array1::from_vec(weights.to_vec()),
            Array1::zeros(2),
            Bitmap::new(),
        )
    }

    #[test]
    fn build_dense_inputs_keep_weighted_residualization_with_centering() {
        let projection = make_projection([10.0, 1.0]);
        let variant = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            Bitmap::new(),
            bitmap_from_indices(&[0]),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let phenotype = PhenotypeBitmap {
            id: "phe1".to_string(),
            cases: bitmap_from_indices(&[0]),
            missing: Bitmap::new(),
        };
        let firth_offsets = Array1::zeros(2);
        let mut scratch = FirthCarrierScratch::default();

        super::build_dense_residualized_inputs(
            &variant,
            &phenotype,
            &projection,
            &firth_offsets,
            &mut scratch,
        )
        .expect("dense input builder should succeed");

        assert_eq!(scratch.raw_genotype.len(), 2);
        assert!((scratch.raw_genotype[0] - 1.0).abs() < 1e-12);
        assert!((scratch.raw_genotype[1] + 1.0).abs() < 1e-12);
        assert_eq!(scratch.carrier_y, vec![1.0, 0.0]);
        assert_eq!(scratch.carrier_offset, vec![0.0, 0.0]);
        // Both samples are carriers after centering, so the non-carrier
        // deviance handed to `fit_snp` is zero.
        assert_eq!(scratch.dense_dev_non_carriers, 0.0);
        assert_eq!(scratch.carrier_g.len(), 2);
    }

    /// A worker's Firth scratch outlives the design it last fit. The dense
    /// carrier inputs `fit_snp` reads match a fresh scratch's for a design of
    /// another covariate count, cohort size or weight gate.
    #[test]
    fn a_reused_scratch_builds_dense_inputs_like_a_fresh_one_across_design_shapes() {
        assert_reused_scratch_matches_fresh(
            |projection, variant, scratch: &mut FirthCarrierScratch| {
                let phenotype = PhenotypeBitmap {
                    id: "phe1".to_string(),
                    cases: projection.phenotype_cases.clone(),
                    missing: Bitmap::new(),
                };
                let offsets = Array1::from_shape_fn(projection.n_samples, |i| 0.1 * i as f64 - 0.2);
                super::build_dense_residualized_inputs(
                    variant, &phenotype, projection, &offsets, scratch,
                )
                .expect("dense input builder should succeed");
                (
                    scratch.carrier_g.clone(),
                    scratch.carrier_y.clone(),
                    scratch.carrier_offset.clone(),
                    scratch.dense_dev_non_carriers,
                )
            },
        );
    }

    #[test]
    fn dense_carrier_extract_matches_fit_snp_from_genotype() {
        use crate::firth::{FirthConfig, FirthRegression, FirthSolver};

        let projection = make_projection([10.0, 1.0]);
        let variant = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            Bitmap::new(),
            bitmap_from_indices(&[0]),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let phenotype = PhenotypeBitmap {
            id: "phe1".to_string(),
            cases: bitmap_from_indices(&[0]),
            missing: Bitmap::new(),
        };
        let firth_offsets = Array1::from_vec(vec![0.25, -0.4]);
        let mut scratch = FirthCarrierScratch::default();
        super::build_dense_residualized_inputs(
            &variant,
            &phenotype,
            &projection,
            &firth_offsets,
            &mut scratch,
        )
        .expect("dense input builder should succeed");

        let solver = FirthSolver::new();
        let config = FirthConfig::default();
        let all_samples = vec![true; scratch.raw_genotype.len()];
        let from_carriers = solver
            .fit_snp_from_carriers(
                &scratch.carrier_g,
                &scratch.carrier_y,
                &scratch.carrier_offset,
                scratch.dense_dev_non_carriers,
                &config,
            )
            .expect("carrier fit");
        let from_genotype = solver
            .fit_snp_from_genotype(
                ndarray::ArrayView1::from(&scratch.raw_genotype),
                ndarray::ArrayView1::from(&scratch.carrier_y),
                ndarray::ArrayView1::from(&scratch.carrier_offset),
                ndarray::ArrayView1::from(&all_samples),
                &config,
            )
            .expect("genotype fit");
        assert_eq!(
            from_carriers.effect.to_bits(),
            from_genotype.effect.to_bits()
        );
        assert_eq!(
            from_carriers.chi_square.to_bits(),
            from_genotype.chi_square.to_bits()
        );
        assert_eq!(
            from_carriers.p_value.to_bits(),
            from_genotype.p_value.to_bits()
        );
    }
}
