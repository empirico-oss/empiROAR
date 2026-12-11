use super::firth_path::{
    build_sparse_carrier_inputs, minor_allele_count_in_projection, restore_stored_alt_effect,
    use_sparse_firth_carrier_path, FirthOnProjection,
};
use super::*;

#[path = "firth_path_dense.rs"]
mod firth_path_dense;

pub(crate) use firth_path_dense::build_dense_residualized_inputs;

pub(crate) fn fit_firth_with_canonical_compact_carriers(
    processor: &VectorizedBatchProcessor,
    variant: StoredAltGenotype<'_>,
    phenotype: &PhenotypeBitmap,
    firth: FirthOnProjection<'_>,
    #[allow(unused_variables)] timing_accumulator: Option<&SampleSetTestTimingAccumulator>,
) -> Result<crate::streaming_firth::StreamingFirthResult, String> {
    let projection = firth.projection();
    let firth_offset_subset = firth.offsets();
    let firth_processor = processor
        .firth_processor
        .as_ref()
        .ok_or_else(|| "Firth processor not initialized".to_string())?;

    #[cfg(feature = "otel")]
    let prep_start = std::time::Instant::now();
    thread_local! {
        static FIRTH_SCRATCH: RefCell<FirthCarrierScratch> = RefCell::new(FirthCarrierScratch::default());
    }
    let fit_result = FIRTH_SCRATCH.with(|scratch_cell| {
        let mut scratch = scratch_cell.borrow_mut();
        let stored_alt = variant.genotype();
        let minor_allele_count = minor_allele_count_in_projection(stored_alt, projection);

        if use_sparse_firth_carrier_path(
            minor_allele_count,
            processor.config.firth_sparse_mac_threshold,
        ) {
            let moments = firth.moments();
            build_sparse_carrier_inputs(variant, projection, firth_offset_subset, &mut scratch)?;
            if scratch.carrier_g.is_empty() {
                return Err("No non-zero genotype values for Firth fit".to_string());
            }
            #[cfg(feature = "otel")]
            let fit_start = std::time::Instant::now();
            let inputs = crate::firth::sparse_carrier::SparseFirthInputs {
                carrier_g: &scratch.carrier_g,
                carrier_y: &scratch.carrier_y,
                carrier_offset: &scratch.carrier_offset,
                carrier_x: &scratch.carrier_x,
                carrier_w_log: &scratch.carrier_w0,
                n_covars: projection.design.n_covars(),
                inv_xtwx_log: &projection.inv_xtwx,
                moments,
            };
            let mut sparse_result = firth_processor.fit_variant_sparse_carrier(&inputs);
            // The carrier walk fitted g' = 2 - g. One negation restores the
            // stored-ALT effect. SE, chi-square, and p are sign-invariant.
            restore_stored_alt_effect(&mut sparse_result, scratch.fitted_minor_allele);
            #[cfg(feature = "otel")]
            if let Some(acc) = timing_accumulator {
                acc.add_firth_fit(fit_start.elapsed());
            }
            Ok(sparse_result)
        } else {
            build_dense_residualized_inputs(
                stored_alt,
                phenotype,
                projection,
                firth_offset_subset,
                &mut scratch,
            )?;
            if scratch.carrier_g.is_empty() {
                return Err("No non-zero genotype values for Firth fit".to_string());
            }
            #[cfg(feature = "otel")]
            let fit_start = std::time::Instant::now();
            let fit = match firth_processor.solver.fit_snp_from_carriers(
                &scratch.carrier_g,
                &scratch.carrier_y,
                &scratch.carrier_offset,
                scratch.dense_dev_non_carriers,
                &firth_processor.config,
            ) {
                Some(stats) => Ok(crate::streaming_firth::StreamingFirthResult::from(stats)),
                None => Ok(crate::streaming_firth::StreamingFirthResult {
                    beta: 0.0,
                    standard_error: f64::NAN,
                    p_value: f64::NAN,
                    odds_ratio: 1.0,
                    chi_square: f64::NAN,
                    converged: false,
                }),
            };
            #[cfg(feature = "otel")]
            if let Some(acc) = timing_accumulator {
                acc.add_firth_fit(fit_start.elapsed());
            }
            fit
        }
    });
    #[cfg(feature = "otel")]
    if let Some(acc) = timing_accumulator {
        acc.add_firth_carrier_projection_or_residualization(prep_start.elapsed());
    }
    fit_result
}

#[cfg(test)]
#[path = "firth_path_fit_tests.rs"]
mod tests;
