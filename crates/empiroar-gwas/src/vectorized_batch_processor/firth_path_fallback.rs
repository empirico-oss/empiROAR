use super::*;
use crate::coding_validation::FirthReprocessError;

/// What forced Firth reprocessing reads for one `(phenotype, sample set,
/// chromosome)`: the block's projection, which carries the Firth null
/// state, and the interned ids its rows carry. Resolved once per block,
/// before the block's targets fan out.
pub(crate) struct FirthReprocessTarget<'a> {
    phenotype: &'a PhenotypeBitmap,
    projection: Arc<PrecomputedProjection>,
    /// The error the pair's rows on this chromosome carry when the
    /// projection holds no Firth null state, built by the first such row.
    firth_error: std::sync::OnceLock<Arc<GwasError>>,
    phenotype_id: Arc<str>,
    sample_set_id: Arc<str>,
    chromosome: Arc<str>,
}

impl FirthReprocessTarget<'_> {
    /// The pair's Firth null state, or the error its rows carry without one.
    fn firth(
        &self,
        processor: &VectorizedBatchProcessor,
    ) -> Result<FirthOnProjection<'_>, &GwasError> {
        self.projection.firth_null().map_err(|error| {
            &**self.firth_error.get_or_init(|| {
                error.row_error(
                    processor,
                    &self.phenotype.id,
                    &self.sample_set_id,
                    &self.chromosome,
                )
            })
        })
    }

    #[cfg(test)]
    pub(crate) fn projection(&self) -> &Arc<PrecomputedProjection> {
        &self.projection
    }
}

/// The reprocess target of `phenotype` in `sample_set_id` on `chromosome`,
/// read from the projection the block's scoring kept.
pub(crate) fn firth_reprocess_target<'a>(
    processor: &VectorizedBatchProcessor,
    phenotype: &'a PhenotypeBitmap,
    sample_set_id: &str,
    chromosome: &str,
) -> Result<FirthReprocessTarget<'a>, FirthReprocessError> {
    // The projection first: a row on a chromosome the open LOCO scope does
    // not serve (a block spanning a boundary) has neither,
    // and reports the projection the block's scoring did not keep.
    let projection = processor
        .projection_home(chromosome)
        .map_err(FirthReprocessError::Other)?
        .get(&phenotype.id, sample_set_id)
        .ok_or_else(|| {
            FirthReprocessError::Other(format!(
                "Projection not cached for phenotype {} ancestry {} chr {}",
                phenotype.id, sample_set_id, chromosome
            ))
        })?;
    let null_model = processor
        .get_precomputed_null_model(phenotype, chromosome, sample_set_id, false)
        .map_err(FirthReprocessError::Other)?;
    if !matches!(&*null_model, NullModel::Logistic(_)) {
        return Err(FirthReprocessError::Other(
            "Expected standard logistic null model for reprocessing".to_string(),
        ));
    }
    Ok(FirthReprocessTarget {
        phenotype,
        projection,
        firth_error: std::sync::OnceLock::new(),
        phenotype_id: processor.intern(&phenotype.id),
        sample_set_id: processor.intern(sample_set_id),
        chromosome: processor.intern(chromosome),
    })
}

/// Fit `variant` with Firth for `target`'s pair, whatever its score row did.
pub(crate) fn reprocess_variant_with_firth(
    processor: &VectorizedBatchProcessor,
    variant: &ETXRoaringGenotype,
    target: &FirthReprocessTarget<'_>,
    complement_scope: super::shared::ComplementScope<'_>,
) -> Result<AssociationResult, FirthReprocessError> {
    thread_local! {
        static REPROCESS_SCRATCH: RefCell<super::shared::PairBitmapScratch> =
            RefCell::new(super::shared::PairBitmapScratch::default());
    }
    let (phenotype, projection) = (target.phenotype, target.projection.as_ref());
    REPROCESS_SCRATCH.with(|scratch_cell| {
        let mut scratch = scratch_cell.borrow_mut();
        // The score-path block setup built the eligible cohort and the
        // (LOCO-aware) fit-present mask into the projection, so `n` and
        // `n_gt_missing` are path-identical to the score-path row.
        let build = match super::shared::build_harmonized_binary_table_within(
            variant,
            &projection.cohort,
            &projection.phenotype_cases,
            &projection.nonzero_weight_mask,
            projection.gate_is_full,
            projection.harmonization_coding,
            complement_scope,
            &RegressionType::FirthRegression,
            &mut scratch,
        ) {
            Ok(Some(build)) => build,
            Ok(None) => {
                return Err(FirthReprocessError::Other(
                    "No valid samples for Firth reprocessing".to_string(),
                ));
            }
            Err(mismatch) => {
                processor.record_variant_coding_mismatch(
                    &target.sample_set_id,
                    &phenotype.id,
                    &target.chromosome,
                    &mismatch,
                );
                return Err(FirthReprocessError::CodingMismatch(mismatch));
            }
        };
        let flipped = build.flipped;
        // Same scored borrow the score path wraps. Do not complement again.
        let variant_scored =
            StoredAltGenotype::from_scored(build.scored_genotype(variant, &scratch));
        let pair = VariantPhenotypePair {
            variant_id: variant.variant_id.clone(),
            phenotype_id: Arc::clone(&target.phenotype_id),
        };
        let row = forced_firth_row(
            processor,
            variant_scored,
            pair,
            &projection.nonzero_weight_mask,
            build.table,
            &target.sample_set_id,
            flipped,
        )
        .map_err(FirthReprocessError::Other)?;
        Ok(match target.firth(processor) {
            Ok(firth) => fit_firth_row(processor, variant_scored, phenotype, firth, row, None),
            Err(error) => firth_failure_result(row, error),
        })
    })
}

/// The row a forced Firth fit stamps, before the fit.
fn forced_firth_row(
    processor: &VectorizedBatchProcessor,
    variant: StoredAltGenotype<'_>,
    pair: VariantPhenotypePair,
    regression_samples: &Bitmap,
    table: BinaryContingencyTable,
    sample_set_id: &Arc<str>,
    flipped: bool,
) -> Result<AssociationResult, String> {
    if regression_samples.is_empty() {
        return Err(format!(
            "No samples with valid null model weights for ancestry '{}'",
            sample_set_id
        ));
    }
    let identity = processor.variant_identity(&variant.genotype().variant_id)?;
    let contingency_or = table.odds_ratio();
    Ok(AssociationResult {
        variant_phenotype_pair: pair,
        sample_set_id: Arc::clone(sample_set_id),
        chromosome: identity.chrom,
        position: identity.position,
        p_value: 1.0,
        score_p_value: None,
        firth_p_value: None,
        spa_p_value: None,
        fe_p_value: None,
        error_details: None,
        error_kind: None,
        result_status: ResultStatus::Ok,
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
        regression_type: RegressionType::FirthRegression,
        table,
        forced_firth: None,
        forced_firth_attempted: None,
        genotype_recoded: Some(flipped),
        reoriented: false,
        fisher_route: None,
        alleles: identity.alleles,
    })
}

/// `row` with the Firth fit of `variant` on `firth` stamped on it, or the
/// failure the fit ended in.
pub(crate) fn fit_firth_row(
    processor: &VectorizedBatchProcessor,
    variant: StoredAltGenotype<'_>,
    phenotype: &PhenotypeBitmap,
    firth: FirthOnProjection<'_>,
    row: AssociationResult,
    timing_accumulator: Option<&SampleSetTestTimingAccumulator>,
) -> AssociationResult {
    if processor.firth_processor.is_none() {
        return firth_failure_result(
            row,
            &GwasError::from_kind(GwasErrorKind::FirthProcessorUnavailable),
        );
    }
    let firth_computation_start = std::time::Instant::now();
    match fit_firth_with_canonical_compact_carriers(
        processor,
        variant,
        phenotype,
        firth,
        timing_accumulator,
    ) {
        Ok(firth_result) => {
            let firth_computation_time = firth_computation_start.elapsed();
            if firth_computation_time.as_millis() > 100 {
                debug!(
                    "VERY EXPENSIVE FIRTH: {} took {:.2?}",
                    variant.genotype().variant_id,
                    firth_computation_time
                );
            }
            if !firth_result.converged {
                return firth_failure_result(
                    row,
                    &GwasError::from_kind(GwasErrorKind::FirthNonConvergence),
                );
            }
            firth_success_result(row, &firth_result)
        }
        Err(e) => {
            warn!(
                "Firth regression failed for variant {}: {} (took {:.2?}), emitting explicit failure",
                variant.genotype().variant_id,
                e,
                firth_computation_start.elapsed()
            );
            firth_failure_result(row, &GwasError::new(GwasErrorKind::FirthFit, Some(e)))
        }
    }
}
