use super::*;
use crate::vectorized_batch_processor::fisher_fallback::CorrectionKind;

pub(crate) fn run_streamlined_score_test(
    processor: &VectorizedBatchProcessor,
    variant_scored: &ETXRoaringGenotype,
    flipped: bool,
    phenotype: &PhenotypeBitmap,
    pair: &VariantPhenotypePair,
    identity: &VariantIdentity,
    score_samples: &Bitmap,
    table: BinaryContingencyTable,
    sample_set_id: &str,
    precomputed_projection: &PrecomputedProjection,
    firth_state: &super::FirthBlockState,
    timing_accumulator: &SampleSetTestTimingAccumulator,
) -> Result<AssociationResult, GwasError> {
    super::BINARY_REGRESSION_SCRATCH.with(|scratch_cell| {
        let mut carrier_scratch = scratch_cell.borrow_mut();
        let score_result = match run_score_test_with_null_model_and_projection(
            processor,
            variant_scored,
            flipped,
            pair,
            identity,
            score_samples,
            table,
            sample_set_id,
            precomputed_projection,
            timing_accumulator,
            &mut carrier_scratch,
        ) {
            Ok(result) => result,
            Err(e) => {
                return Err(GwasError::new(GwasErrorKind::ScoreComputation, Some(e)));
            }
        };

        let spa_outcome = maybe_apply_spa_correction(
            processor,
            score_samples,
            precomputed_projection,
            &mut carrier_scratch,
            score_result,
        );
        // A configured SPA Fisher skip is the terminal test. Firth must not
        // replace that headline, including when the processor is constructed
        // with both solvers.
        let mut score_result = match spa_outcome {
            SpaCorrectionOutcome::FisherSkip(row) => return Ok(row),
            SpaCorrectionOutcome::Continue(row) => row,
        };
        let firth_threshold = processor.config.firth_pvalue_threshold;
        let score_p_value = score_result.score_p_value.unwrap_or(score_result.p_value);
        // `enable_firth_fallback` is the switch. The threshold field keeps
        // its configured value when Firth does not run, and that value must
        // not enter the p-gate or the Firth Fisher skip. Without Firth, a
        // failed SPA still withholds the score headline below `--spa-pthresh`.
        if !processor.config.enable_firth_fallback {
            if processor.config.spa_enabled {
                score_result.withdraw_failed_spa_score_headline(processor.config.spa_pthresh);
            }
            return Ok(score_result);
        }

        // Keep the gate as a positive `<` so NaN comparisons short-circuit the
        // Firth fallback (NaN < anything is false): score-insufficient-
        // information rows never attempt a Firth fit.
        if !(score_p_value < firth_threshold) {
            return Ok(score_result);
        }
        // A triggered fallback skips even when the null precompute already
        // failed, so that row is not stamped `firth_null_model_unavailable`.
        score_result = match fisher_skip_if_triggered(
            processor.config.fisher,
            score_result,
            CorrectionKind::Firth,
        ) {
            FisherSkipDecision::Skip(row) => return Ok(row),
            FisherSkipDecision::Continue(row) => row,
        };
        match firth_state {
            super::FirthBlockState::OnProjection => {
                Ok(match precomputed_projection.firth_null() {
                    Ok(firth) => {
                        // Harmonization already decoded this borrow. A second
                        // complement here would flip the allele score just tested.
                        let stored_alt =
                            super::firth_path::StoredAltGenotype::from_scored(variant_scored);
                        run_firth_on_projection(
                            processor,
                            stored_alt,
                            phenotype,
                            firth,
                            score_result,
                            timing_accumulator,
                        )
                    }
                    Err(error) => super::firth_path::firth_failure_result(
                        score_result,
                        &error.row_error(
                            processor,
                            &phenotype.id,
                            sample_set_id,
                            &identity.key_chrom,
                        ),
                    ),
                })
            }
            super::FirthBlockState::Unavailable { error } => {
                Ok(super::firth_path::firth_failure_result(score_result, error))
            }
            super::FirthBlockState::PrecomputeFailed { reason } => Ok(
                annotate_firth_precompute_failed(score_result, Arc::clone(reason)),
            ),
            super::FirthBlockState::Disabled => Ok(score_result),
        }
    })
}

/// What SPA did with a finished score row. A Fisher skip is terminal even
/// when Firth runs beside SPA.
pub(crate) enum SpaCorrectionOutcome {
    Continue(AssociationResult),
    FisherSkip(AssociationResult),
}

#[inline]
pub(crate) fn maybe_apply_spa_correction(
    processor: &VectorizedBatchProcessor,
    score_samples: &Bitmap,
    precomputed_projection: &PrecomputedProjection,
    carrier_scratch: &mut crate::vectorized_batch_processor::BinaryRegressionScratch,
    mut score_result: AssociationResult,
) -> SpaCorrectionOutcome {
    let Some(score_u) = score_result.score_statistic else {
        return SpaCorrectionOutcome::Continue(score_result);
    };
    let Some(information) = score_result.score_variance else {
        return SpaCorrectionOutcome::Continue(score_result);
    };
    if !spa_z_gate_open(
        &processor.config,
        processor.covariate_matrix.is_some(),
        score_u,
        information,
    ) {
        return SpaCorrectionOutcome::Continue(score_result);
    }
    score_result = match fisher_skip_if_triggered(
        processor.config.fisher,
        score_result,
        CorrectionKind::Spa,
    ) {
        FisherSkipDecision::Skip(row) => return SpaCorrectionOutcome::FisherSkip(row),
        FisherSkipDecision::Continue(row) => row,
    };

    match resolve_spa_correction(
        carrier_scratch,
        score_samples,
        precomputed_projection,
        score_u,
        information,
    ) {
        Ok(spa_result) => {
            return SpaCorrectionOutcome::Continue(crate::headline_effect::apply_spa_success(
                score_result,
                score_u,
                &spa_result,
            ));
        }
        Err(spa_failure) => {
            annotate_spa_failure(
                score_result.error_kind.is_none(),
                &mut score_result,
                spa_failure,
            );
        }
    }

    SpaCorrectionOutcome::Continue(score_result)
}

#[cfg(test)]
std::thread_local! {
    /// Forces the next SPA correction to the named solver rejection. The
    /// Disabled-arm test uses the slot so the score path, not the row method
    /// alone, withholds the headline. The slot is thread-local and is
    /// consumed by `take()` on the calling thread. It only forces the failure
    /// if `resolve_spa_correction` runs on that same thread. Today's
    /// single-variant tests do. A later parallel
    /// `process_variants_with_sample_filter` would not see a slot set on the
    /// parent thread.
    pub(crate) static FORCED_SPA_FAILURE: std::cell::Cell<Option<crate::spa::SpaFailure>> =
        const { std::cell::Cell::new(None) };
    /// Forces the next canonical Firth fit to `FirthNonConvergence`. The slot
    /// is taken before the fit, so an error from the compact fit cannot leave
    /// it set for a later test. Consumed once. Same thread-local constraint
    /// as `FORCED_SPA_FAILURE`: the slot is seen only when
    /// `run_firth_on_projection` runs on the thread that set it.
    pub(crate) static FORCED_FIRTH_FAILURE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[inline]
fn resolve_spa_correction(
    carrier_scratch: &mut crate::vectorized_batch_processor::BinaryRegressionScratch,
    score_samples: &Bitmap,
    precomputed_projection: &PrecomputedProjection,
    score_u: f64,
    information: f64,
) -> Result<crate::spa::SpaResult, crate::spa::SpaFailure> {
    #[cfg(test)]
    if let Some(failure) = FORCED_SPA_FAILURE.with(|slot| slot.take()) {
        return Err(failure);
    }
    crate::vectorized_batch_processor::spa_path::run_spa_correction(
        carrier_scratch,
        score_samples,
        precomputed_projection,
        score_u,
        information,
    )
}

#[inline]
fn annotate_spa_failure(
    should_annotate: bool,
    score_result: &mut AssociationResult,
    spa_failure: crate::spa::SpaFailure,
) {
    if !should_annotate {
        return;
    }
    let failure = GwasError::new(
        GwasErrorKind::SpaCorrectionFailed,
        Some(spa_failure.to_string()),
    );
    score_result.error_kind = Some(failure.kind());
    score_result.error_details = Some(failure.to_error_details());
    score_result.refresh_result_status();
}

/// Required-correction gate, before the Fisher fallback. A closed gate keeps
/// the score row. An open gate then asks the Fisher policy.
#[inline]
fn spa_z_gate_open(
    config: &VectorizedBatchConfig,
    has_covariates: bool,
    score_u: f64,
    information: f64,
) -> bool {
    if !config.spa_enabled || !has_covariates {
        return false;
    }
    if !score_u.is_finite() || !information.is_finite() || information <= 0.0 {
        return false;
    }
    let z_abs = (score_u * score_u / information).sqrt();
    z_abs.is_finite() && z_abs >= config.spa_z_threshold
}

/// Owned-row decision so a miss returns the same row without a clone.
pub(crate) enum FisherSkipDecision {
    Continue(AssociationResult),
    Skip(AssociationResult),
}

/// One ask after a correction gate is already open. The policy reads the
/// score row's table and stamps Fisher when the row is within both
/// ceilings. The MAC ceiling is the emitted row's effective minor allele
/// count.
#[inline]
pub(crate) fn fisher_skip_if_triggered(
    fisher: FisherHeadline,
    score_result: AssociationResult,
    kind: CorrectionKind,
) -> FisherSkipDecision {
    match fisher.decide(FisherOpportunity::SparseCorrection {
        kind,
        table: &score_result.table,
    }) {
        FisherDecision::Emit { reason, route } => {
            FisherSkipDecision::Skip(stamp_configured_fisher_skip(score_result, reason, route))
        }
        FisherDecision::Decline => FisherSkipDecision::Continue(score_result),
    }
}

/// Configured Fisher fallback. The policy's reason names the correction and
/// both ceilings it met. SPA and Firth share the headline stamp.
///
/// Reuse a finite companion `fe_p_value`. Otherwise compute Fisher once from
/// the four cells. The kind does not describe `FisherExact`, so the headline
/// stays rankable and the status is `OkWithCaveat`. The headline effect
/// matches a native Fisher row: contingency log-odds, no standard error, and
/// the contingency odds ratio. `score_beta` and `score_odds_ratio` stay for
/// audit.
#[inline]
fn stamp_configured_fisher_skip(
    mut row: AssociationResult,
    reason: Option<GwasError>,
    route: crate::entities::FisherRoute,
) -> AssociationResult {
    let fe_p = row
        .fe_p_value
        .filter(|p| p.is_finite())
        .unwrap_or_else(|| row.table.fisher_exact_p_value());
    row.contingency_odds_ratio = row.table.odds_ratio();
    row.error_kind = reason.as_ref().map(GwasError::kind);
    row.error_details = reason.as_ref().map(GwasError::to_error_details);
    row.adopt_fisher_headline(fe_p);
    row.stamp_fisher_route(route);
    row
}

/// Stamp the canonical triplet-level cause onto a row whose Firth fallback
/// was skipped because the per-triplet null precompute had already failed.
/// The row needed Firth (its score p is below the threshold) and did not get
/// it, so its headline is null and it is `Failed`. `chi_square` backs the
/// headline, so it is cleared with it; `score_p_value` and the score statistic
/// and variance stay for diagnosis.
#[inline]
pub(crate) fn annotate_firth_precompute_failed(
    mut score_result: AssociationResult,
    reason: Arc<str>,
) -> AssociationResult {
    let failure = GwasError::new(
        GwasErrorKind::FirthNullModelUnavailable,
        Some(reason.to_string()),
    );
    score_result.chi_square = None;
    score_result.error_kind = Some(failure.kind());
    score_result.error_details = Some(failure.to_error_details());
    score_result.refresh_result_status();
    score_result
}

/// Decision about which binary test to run for a single
/// `(variant, phenotype)` pair, computed once from the contingency
/// table and the post-weight valid-sample count. Encodes the routing
/// rules as a value so [`score_one_pair`] reads as a top-to-bottom
/// composition instead of a nested `if min_cell_count < threshold ||
/// valid_count < 10`.
pub(crate) enum TestRoute {
    /// Run the score test first; the Fisher policy decides a failure.
    Score,
    /// Skip directly to Fisher exact. `reason` is `Some(...)` when the
    /// routing is forced by the `valid_count < 10` guard and `None`
    /// when it is forced by the contingency-table MCC threshold (in
    /// which case the row is annotated as a configured Fisher
    /// fallback, not a regression failure).
    Fisher {
        reason: Option<GwasError>,
        route: crate::entities::FisherRoute,
    },
}

/// Pure decision function over `(table, valid_count, config)`. Lifted
/// from `score_one_pair` so a unit test can pin the decision table
/// without needing a full processor + projection scaffold.
pub(crate) fn choose_test_route(
    table: &BinaryContingencyTable,
    valid_count: u32,
    config: &VectorizedBatchConfig,
) -> TestRoute {
    let opportunity = if valid_count < crate::vectorized_batch_processor::FEW_SAMPLES_FISHER_FLOOR {
        FisherOpportunity::FewSamples
    } else {
        FisherOpportunity::LowCalledCell {
            min_cell_count: table.min_cell_count,
        }
    };
    match config.fisher.decide(opportunity) {
        FisherDecision::Emit { reason, route } => TestRoute::Fisher { reason, route },
        FisherDecision::Decline => TestRoute::Score,
    }
}

/// A score error is always `score_computation`: `run_streamlined_score_test`
/// wraps every score `Err` in it. The policy emits that error as the Fisher
/// row `emit_fisher` builds, inside or outside the ceilings; only a test policy
/// that declines every opportunity leaves the error to the pair.
#[inline]
fn after_score_failure(
    fisher: FisherHeadline,
    score_failure: GwasError,
    emit_fisher: impl FnOnce(
        GwasError,
        crate::entities::FisherRoute,
    ) -> Result<AssociationResult, String>,
) -> Result<AssociationResult, String> {
    match fisher.decide(FisherOpportunity::ScoreError) {
        FisherDecision::Emit { route, .. } => emit_fisher(score_failure, route),
        FisherDecision::Decline => Err(score_failure.to_error_details()),
    }
}

/// Run the test chosen by [`choose_test_route`], recording the per-route
/// timing slice and OpenTelemetry duration. Returns the
/// `Result<AssociationResult, String>` the composer flattens through
/// `finalize_emitted_pair_result`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_chosen_test(
    processor: &VectorizedBatchProcessor,
    route: TestRoute,
    pair: &VariantPhenotypePair,
    identity: &VariantIdentity,
    bundle: &PhenotypeProjectionBundle<'_>,
    variant_scored: &ETXRoaringGenotype,
    flipped: bool,
    table: BinaryContingencyTable,
    sample_set_id: &str,
    sample_set_id_arc: &Arc<str>,
    timing_accumulator: &SampleSetTestTimingAccumulator,
    preprocessing_split: ScorePreprocessingSplit,
) -> Result<AssociationResult, String> {
    match route {
        TestRoute::Fisher { reason, route } => {
            // Only the called-cell route emits without a reason. The note
            // carries no error kind, so the row's status is unchanged.
            let called_cell_note = reason.is_none().then(|| {
                processor
                    .config
                    .fisher
                    .called_cell_note(table.min_cell_count)
            });
            crate::vectorized_batch_processor::fisher_exact::emit_fisher_exact_result(
                pair,
                identity,
                table,
                reason,
                route,
                sample_set_id_arc,
                sample_set_id,
                timing_accumulator,
                flipped,
            )
            .map(|mut row| {
                if called_cell_note.is_some() {
                    row.error_details = called_cell_note;
                }
                row
            })
        }
        TestRoute::Score => {
            timing_accumulator
                .add_score_preprocessing_sample_filter(preprocessing_split.filtering_time);
            timing_accumulator
                .add_score_preprocessing_allele_count(preprocessing_split.allele_count_time);

            let projection = bundle.projection.as_ref();
            let firth_state = &bundle.firth_state;
            let score_samples = &projection.nonzero_weight_mask;
            let score_path_start = std::time::Instant::now();
            let score_path_result = match run_streamlined_score_test(
                processor,
                variant_scored,
                flipped,
                bundle.phenotype,
                pair,
                identity,
                score_samples,
                table,
                sample_set_id,
                projection,
                firth_state,
                timing_accumulator,
            ) {
                Ok(result) => Ok(result),
                Err(score_failure) => {
                    after_score_failure(processor.config.fisher, score_failure, |failure, route| {
                        crate::vectorized_batch_processor::fisher_exact::emit_fisher_exact_result(
                            pair,
                            identity,
                            table,
                            Some(failure),
                            route,
                            sample_set_id_arc,
                            sample_set_id,
                            timing_accumulator,
                            flipped,
                        )
                    })
                }
            };

            let elapsed = score_path_start.elapsed();
            record_score_or_firth_timing(
                timing_accumulator,
                score_path_result.as_ref().ok(),
                elapsed,
                sample_set_id,
            );
            score_path_result
        }
    }
}

/// Pre-test preprocessing time split. Carried through `run_chosen_test`
/// so the Score arm records the two slices the score timing dashboard
/// expects; the Fisher arm discards them.
#[derive(Clone, Copy)]
pub(crate) struct ScorePreprocessingSplit {
    pub(crate) filtering_time: std::time::Duration,
    pub(crate) allele_count_time: std::time::Duration,
}

/// Charge `elapsed` to the score or firth timing slice based on the
/// produced row's `regression_type`. Pulled out so the composer reads
/// "run -> record timing" as a sequence of two named operations.
fn record_score_or_firth_timing(
    timing_accumulator: &SampleSetTestTimingAccumulator,
    test_result: Option<&AssociationResult>,
    elapsed: std::time::Duration,
    _sample_set_id: &str,
) {
    let Some(test_result) = test_result else {
        return;
    };
    match test_result.regression_type {
        RegressionType::ScoreTest | RegressionType::SPA => {
            timing_accumulator.add_score(elapsed);
            #[cfg(feature = "otel")]
            empiroar_runtime::telemetry::record_gwas_test_variant_duration(
                _sample_set_id,
                "score",
                elapsed.as_secs_f64(),
            );
        }
        RegressionType::FirthRegression => {
            timing_accumulator.add_firth(elapsed);
            #[cfg(feature = "otel")]
            empiroar_runtime::telemetry::record_gwas_test_variant_duration(
                _sample_set_id,
                "firth",
                elapsed.as_secs_f64(),
            );
        }
        _ => {}
    }
}

#[cfg(test)]
mod firth_precompute_failed_tests {
    use super::*;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
    use empiroar_core::phenotype::PhenotypeBitmap;
    use empiroar_identity::sample_utils::SampleFilterBuilder;

    const PRECOMPUTE_FAILURE_REASON: &str = "Firth null model failed to converge (test seed)";

    fn build_phenotype(
        id: &str,
        n_samples: u32,
        case_range: std::ops::Range<u32>,
    ) -> PhenotypeBitmap {
        let mut cases = Bitmap::new();
        for idx in case_range {
            cases.add(idx);
        }
        let missing = Bitmap::new();
        assert!((n_samples as u64) >= cases.cardinality());
        PhenotypeBitmap {
            id: id.to_string(),
            cases,
            missing,
        }
    }

    fn run_single_result(
        processor: &VectorizedBatchProcessor,
        variant: ETXRoaringGenotype,
        phenotype: &PhenotypeBitmap,
        n_samples: u32,
    ) -> crate::AssociationResult {
        let sample_filter = SampleFilterBuilder::from_sample_count(n_samples);
        let results = processor
            .process_variants_with_sample_filter(
                &[variant],
                super::variant_selection::VariantSelection::all(1),
                std::slice::from_ref(phenotype),
                &sample_filter,
                "all_samples",
            )
            .expect("process variants");
        assert_eq!(results.len(), 1);
        results.into_iter().next().expect("single result")
    }

    fn build_processor_with_firth_precompute_failed(
        n_samples: u32,
        phenotype: &PhenotypeBitmap,
        fe_score_row_mode: FeScoreRowMode,
        sample_set_id: &str,
        chromosome: &str,
    ) -> VectorizedBatchProcessor {
        let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("s{i}")).collect();
        let mut config = VectorizedBatchConfig::default();
        config.enable_firth_fallback = true;
        config.firth_pvalue_threshold = 1.0;
        config.set_min_cell_count_threshold(1);
        config.fe_score_row_mode = fe_score_row_mode;
        let processor = VectorizedBatchProcessorBuilder::new(
            sample_ids,
            config,
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor init");

        crate::vectorized_batch_processor::null_model::precompute_standard_null_models(
            &processor,
            std::slice::from_ref(phenotype),
        )
        .expect("standard null model precompute");

        processor.record_firth_precompute_failure(
            &phenotype.id,
            sample_set_id,
            chromosome,
            PRECOMPUTE_FAILURE_REASON,
        );

        processor
    }

    #[test]
    fn firth_precompute_failed_keeps_the_score_p_value_but_emits_no_headline() {
        use crate::entities::GwasErrorKind;

        let n_samples = 120u32;
        let phenotype = build_phenotype("phe_firth_precompute_failed", n_samples, 0..60);
        let processor = build_processor_with_firth_precompute_failed(
            n_samples,
            &phenotype,
            FeScoreRowMode::Off,
            "all_samples",
            "",
        );

        let mut variant = ETXRoaringGenotype::new("chr1:2000:A:G".to_string());
        for idx in 0u32..20 {
            variant.hets.add(idx);
        }
        for idx in 60u32..70 {
            variant.hets.add(idx);
        }
        for idx in [20u32, 21, 70, 71] {
            variant.encoded_homs.add(idx);
        }

        let row = run_single_result(&processor, variant, &phenotype, n_samples);

        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert!(row.p_value.is_finite());
        assert!(row.score_p_value.is_some_and(|p| p.is_finite()));
        assert_eq!(
            row.error_kind,
            Some(GwasErrorKind::FirthNullModelUnavailable)
        );
        assert_eq!(row.result_status, ResultStatus::Failed);
        assert_eq!(
            crate::entities::emitted_headline_p_value(
                row.p_value,
                &row.regression_type,
                row.error_kind,
            ),
            None
        );
        assert_eq!(row.chi_square, None, "no statistic backs a null headline");
        assert!(row.score_statistic.is_some() && row.score_variance.is_some());
        let details = row.error_details.expect("error_details");
        assert!(details.contains(PRECOMPUTE_FAILURE_REASON));
        assert!(row.firth_p_value.is_none());
        assert!(row.fe_p_value.is_none());
    }

    /// Both live ceilings are breached, so the skip wins even though the Firth
    /// null precompute already failed. The unavailable stamp is not applied.
    #[test]
    fn firth_precompute_failed_with_both_ceilings_breached_emits_fisher() {
        use crate::entities::GwasErrorKind;

        let n_samples = 40u32;
        let phenotype = build_phenotype("phe_firth_precompute_skip", n_samples, 0..20);
        let mut processor = build_processor_with_firth_precompute_failed(
            n_samples,
            &phenotype,
            FeScoreRowMode::Off,
            "all_samples",
            "",
        );
        processor.set_min_cell_count_threshold_for_test(0);
        let mut variant = ETXRoaringGenotype::new("chr1:4222:A:G".to_string());
        variant.hets.add(20);
        let row = run_single_result(&processor, variant, &phenotype, n_samples);
        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(
            row.error_kind,
            Some(GwasErrorKind::RegressionSkippedLowSampleBound)
        );
        let details = row.error_details.as_deref().expect("skip details");
        assert!(details.contains("firth skipped"), "{details}");
        assert!(
            !details.contains(PRECOMPUTE_FAILURE_REASON),
            "a ceiling skip must not stamp the precompute failure: {details}"
        );
    }

    /// One ceiling holds, so the precompute failure is still the terminal
    /// stamp. The fallback does not hide that the Firth null was unusable.
    #[test]
    fn firth_precompute_failed_with_one_ceiling_holding_keeps_unavailable() {
        use crate::entities::GwasErrorKind;

        let n_samples = 40u32;
        let phenotype = build_phenotype("phe_firth_precompute_holds", n_samples, 0..20);
        let mut processor = build_processor_with_firth_precompute_failed(
            n_samples,
            &phenotype,
            FeScoreRowMode::Off,
            "all_samples",
            "",
        );
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_emcc_for_test(0.0);
        let mut variant = ETXRoaringGenotype::new("chr1:4223:A:G".to_string());
        variant.hets.add(20);
        let row = run_single_result(&processor, variant, &phenotype, n_samples);
        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert_eq!(
            row.error_kind,
            Some(GwasErrorKind::FirthNullModelUnavailable)
        );
        let details = row.error_details.as_deref().expect("unavailable details");
        assert!(details.contains(PRECOMPUTE_FAILURE_REASON), "{details}");
    }

    #[test]
    fn firth_precompute_failed_with_always_fisher_exact_keeps_companion_fe_p_value() {
        use crate::entities::GwasErrorKind;

        let n_samples = 120u32;
        let phenotype = build_phenotype("phe_firth_precompute_failed_fea", n_samples, 0..60);
        let processor = build_processor_with_firth_precompute_failed(
            n_samples,
            &phenotype,
            FeScoreRowMode::Always,
            "all_samples",
            "",
        );

        let mut variant = ETXRoaringGenotype::new("chr1:2100:A:G".to_string());
        for idx in 0u32..20 {
            variant.hets.add(idx);
        }
        for idx in 60u32..70 {
            variant.hets.add(idx);
        }
        for idx in [20u32, 21, 70, 71] {
            variant.encoded_homs.add(idx);
        }

        let row = run_single_result(&processor, variant, &phenotype, n_samples);

        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert_eq!(
            row.error_kind,
            Some(GwasErrorKind::FirthNullModelUnavailable)
        );
        assert!(row.fe_p_value.is_some());
        let actual_fe = row.fe_p_value.expect("fe p-value");
        let expected_fe = empiroar_regression::fast_fisher_exact_p_value(
            row.table.n_alt_cases as i32,
            row.table.n_ref_cases as i32,
            row.table.n_alt_controls as i32,
            row.table.n_ref_controls as i32,
        );
        assert!((actual_fe - expected_fe).abs() < 1e-12);
        assert!(row.firth_p_value.is_none());
    }

    #[test]
    fn firth_precompute_failed_short_circuit_does_not_record_zero_firth_attempts() {
        let n_samples = 120u32;
        let phenotype = build_phenotype("phe_no_firth_attempts", n_samples, 0..60);
        let processor = build_processor_with_firth_precompute_failed(
            n_samples,
            &phenotype,
            FeScoreRowMode::Off,
            "all_samples",
            "",
        );

        let mut variants = Vec::new();
        for vid in 0u64..50 {
            let mut variant = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 9100u64 + vid * 10));
            for idx in 0u32..20 {
                variant.hets.add(idx);
            }
            for idx in 60u32..70 {
                variant.hets.add(idx);
            }
            for idx in [20u32, 21, 70, 71] {
                variant.encoded_homs.add(idx);
            }
            variants.push(variant);
        }

        let sample_filter = SampleFilterBuilder::from_sample_count(n_samples);
        let variant_count = variants.len();
        let results = processor
            .process_variants_with_sample_filter(
                &variants,
                super::variant_selection::VariantSelection::all(variant_count),
                std::slice::from_ref(&phenotype),
                &sample_filter,
                "all_samples",
            )
            .expect("process variants");
        assert_eq!(results.len(), variants.len());

        let firth_row_count = results
            .iter()
            .filter(|r| r.regression_type == RegressionType::FirthRegression)
            .count();
        assert_eq!(firth_row_count, 0);

        let score_row_count = results
            .iter()
            .filter(|r| r.regression_type == RegressionType::ScoreTest)
            .count();
        assert_eq!(score_row_count, results.len());
    }
}

#[cfg(test)]
mod choose_test_route_tests {
    use super::*;
    use crate::entities::BinaryContingencyTable;

    /// Build a contingency table whose only relevant field is
    /// `min_cell_count`. The route function only inspects that and
    /// `valid_count`; everything else here is filler so the struct
    /// literal type-checks.
    fn table_with_min_cell(min_cell_count: u32) -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: 2,
            n_alt_controls: 2,
            n_ref_cases: 8,
            n_ref_controls: 8,
            n: 10,
            n_cases: 5,
            n_controls: 5,
            n_alt_alleles: 4,
            n_ref_alleles: 16,
            min_cell_count,
            n_gt_missing: 0,
        }
    }

    fn config_with_mcc(min_cell_count_threshold: u32) -> VectorizedBatchConfig {
        let mut cfg = VectorizedBatchConfig::default();
        cfg.set_min_cell_count_threshold(min_cell_count_threshold);
        cfg
    }

    #[test]
    fn valid_count_below_ten_routes_to_fisher_with_reason() {
        let table = table_with_min_cell(5);
        let config = config_with_mcc(0);
        match choose_test_route(&table, 9, &config) {
            TestRoute::Fisher { reason, route } => {
                assert_eq!(route, crate::entities::FisherRoute::FewSamples);
                let failure = reason.expect("valid_count < 10 must annotate the reason");
                assert_eq!(
                    failure.kind(),
                    GwasErrorKind::FisherFallbackInsufficientSamplesForRegression,
                );
            }
            TestRoute::Score => panic!("expected Fisher route for valid_count < 10"),
        }
    }

    #[test]
    fn min_cell_below_threshold_routes_to_fisher_without_reason() {
        let table = table_with_min_cell(3);
        let config = config_with_mcc(5);
        match choose_test_route(&table, 100, &config) {
            TestRoute::Fisher { reason, route } => {
                assert_eq!(route, crate::entities::FisherRoute::CalledCell);
                assert!(
                    reason.is_none(),
                    "MCC-driven Fisher route must not annotate a regression failure"
                );
            }
            TestRoute::Score => panic!("expected Fisher route for min_cell_count < threshold"),
        }
    }

    #[test]
    fn min_cell_at_or_above_threshold_routes_to_score() {
        let table = table_with_min_cell(5);
        let config = config_with_mcc(5);
        assert!(matches!(
            choose_test_route(&table, 100, &config),
            TestRoute::Score
        ));
    }

    #[test]
    fn valid_count_guard_takes_precedence_over_mcc_threshold() {
        // valid_count < 10 must produce the "insufficient samples" reason
        // even if the MCC threshold would otherwise also force Fisher; the
        // two arms cover distinct failure semantics and must not be merged.
        let table = table_with_min_cell(0);
        let config = config_with_mcc(100);
        match choose_test_route(&table, 9, &config) {
            TestRoute::Fisher { reason, route } => {
                assert_eq!(route, crate::entities::FisherRoute::FewSamples);
                let failure = reason.expect("guard arm must annotate a reason");
                assert_eq!(
                    failure.kind(),
                    GwasErrorKind::FisherFallbackInsufficientSamplesForRegression,
                );
            }
            TestRoute::Score => panic!("expected Fisher route for valid_count < 10"),
        }
    }

    /// `choose_test_route` maps a declined few-sample or low-cell opportunity
    /// to the score test. `spa_runtime_tests` drives both declines through
    /// `process_variants_with_sample_filter`.
    #[test]
    fn a_declined_route_keeps_few_samples_and_low_cells_on_the_score_test() {
        let table = table_with_min_cell(0);
        let mut config = config_with_mcc(100);
        config.fisher = config.fisher.declining_for_test();
        for valid_count in [9, 100] {
            assert!(
                matches!(
                    choose_test_route(&table, valid_count, &config),
                    TestRoute::Score
                ),
                "valid_count {valid_count}"
            );
        }
    }

    const SCORE_ERROR_VARIANT: &str = "chr7:1234:A:G";

    fn score_error_processor() -> VectorizedBatchProcessor {
        let sample_ids: Vec<String> = (0..20u32).map(|i| format!("s{i}")).collect();
        VectorizedBatchProcessorBuilder::new(
            sample_ids,
            VectorizedBatchConfig::default(),
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor")
    }

    fn score_error_table() -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: 8,
            n_ref_cases: 2,
            n_alt_controls: 1,
            n_ref_controls: 9,
            n: 20,
            n_cases: 10,
            n_controls: 10,
            n_alt_alleles: 9,
            n_ref_alleles: 31,
            min_cell_count: 1,
            n_gt_missing: 0,
        }
    }

    /// `score_computation` emits Fisher even when a ceiling is 0; only a
    /// declining test policy leaves the error to the pair.
    /// `compute_score_directly_from_bitmaps` has no `Err` return, so this is
    /// the seam `run_chosen_test` calls.
    #[test]
    fn a_score_computation_error_emits_fisher_under_every_ceiling() {
        let table = score_error_table();
        let expected_fe = empiroar_regression::fast_fisher_exact_p_value(
            table.n_alt_cases as i32,
            table.n_ref_cases as i32,
            table.n_alt_controls as i32,
            table.n_ref_controls as i32,
        );
        assert!(expected_fe.is_finite());
        let computation = || {
            GwasError::from_kind(GwasErrorKind::ScoreComputation)
                .with_detail("singular information matrix")
        };
        let emit = |reason: GwasError, route| {
            assert_eq!(reason.kind(), GwasErrorKind::ScoreComputation);
            assert_eq!(route, crate::entities::FisherRoute::FailedFit);
            let processor = score_error_processor();
            let identity = processor
                .variant_identity(SCORE_ERROR_VARIANT)
                .expect("identity");
            let pair = VariantPhenotypePair {
                variant_id: SCORE_ERROR_VARIANT.to_string(),
                phenotype_id: Arc::from("phe"),
            };
            let sample_set_id: Arc<str> = Arc::from("all_samples");
            let timing = SampleSetTestTimingAccumulator::default();
            crate::vectorized_batch_processor::fisher_exact::emit_fisher_exact_result(
                &pair,
                &identity,
                table,
                Some(reason),
                route,
                &sample_set_id,
                "all_samples",
                &timing,
                false,
            )
        };
        let ceilings = [
            FisherHeadline::default(),
            FisherHeadline::default().with_sparse_fallback(0, 3.0),
            FisherHeadline::default().with_sparse_fallback(100, 0.0),
        ];
        for fisher in ceilings {
            let row = after_score_failure(fisher, computation(), emit).expect("emitted");
            assert_eq!(row.regression_type, RegressionType::FisherExact);
            assert_eq!(row.error_kind, Some(GwasErrorKind::ScoreComputation));
            assert_eq!(
                row.fisher_route,
                Some(crate::entities::FisherRoute::FailedFit)
            );
            assert_eq!(row.fe_p_value, Some(expected_fe));
            assert_eq!(
                crate::entities::emitted_headline_p_value(
                    row.p_value,
                    &row.regression_type,
                    row.error_kind,
                ),
                None
            );
        }

        let declined = after_score_failure(
            FisherHeadline::default().declining_for_test(),
            computation(),
            |_, _| panic!("a declined score computation must not emit Fisher"),
        )
        .expect_err("a declined score computation is the pair's error");
        assert!(
            declined.contains("singular information matrix"),
            "{declined}"
        );
    }
}

#[cfg(test)]
mod spa_gating_tests {
    use super::*;

    fn config(spa_enabled: bool, spa_z_threshold: f64) -> VectorizedBatchConfig {
        let mut cfg = VectorizedBatchConfig::default();
        cfg.spa_enabled = spa_enabled;
        cfg.spa_z_threshold = spa_z_threshold;
        cfg
    }

    fn z_open(
        cfg: &VectorizedBatchConfig,
        has_covariates: bool,
        score_u: f64,
        information: f64,
    ) -> bool {
        spa_z_gate_open(cfg, has_covariates, score_u, information)
    }

    #[test]
    fn spa_disabled_never_opens_the_z_gate() {
        let cfg = config(false, 2.0);
        assert!(!z_open(&cfg, true, 2.0, 1.0));
    }

    #[test]
    fn missing_covariates_never_opens_the_z_gate() {
        let cfg = config(true, 2.0);
        assert!(!z_open(&cfg, false, 2.0, 1.0));
    }

    #[test]
    fn non_positive_or_non_finite_information_never_opens_the_z_gate() {
        let cfg = config(true, 2.0);
        assert!(!z_open(&cfg, true, 2.0, 0.0));
        assert!(!z_open(&cfg, true, 2.0, -1.0));
        assert!(!z_open(&cfg, true, 2.0, f64::INFINITY));
    }

    #[test]
    fn z_threshold_is_inclusive_at_boundary() {
        let cfg = config(true, 2.0);
        assert!(z_open(&cfg, true, 2.0, 1.0));
        assert!(!z_open(&cfg, true, 1.999_999_9, 1.0));
    }
}

#[cfg(test)]
mod spa_failure_annotation_tests {
    use super::*;
    use crate::entities::{
        BinaryContingencyTable, GwasErrorKind, ResultStatus, VariantPhenotypePair,
    };
    use crate::spa::SpaFailure;

    fn base_row() -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "chr1:100:A:G".to_string(),
                phenotype_id: Arc::from("phe"),
            },
            sample_set_id: Arc::from("ss"),
            chromosome: Arc::from("chr1"),
            position: 100,
            p_value: 0.5,
            score_p_value: Some(0.5),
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
            contingency_odds_ratio: None,
            beta: None,
            standard_error: None,
            chi_square: Some(1.0),
            score_statistic: Some(1.0),
            score_variance: Some(1.0),
            regression_type: RegressionType::ScoreTest,
            table: BinaryContingencyTable {
                n_alt_cases: 1,
                n_alt_controls: 1,
                n_ref_cases: 9,
                n_ref_controls: 9,
                n: 20,
                n_cases: 10,
                n_controls: 10,
                n_alt_alleles: 2,
                n_ref_alleles: 18,
                min_cell_count: 1,
                n_gt_missing: 0,
            },
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        }
    }

    #[test]
    fn annotate_spa_failure_sets_canonical_error_kind_and_details() {
        let mut row = base_row();
        let score_beta = 0.37_f32;
        row.beta = Some(score_beta);
        row.score_beta = Some(score_beta);
        annotate_spa_failure(true, &mut row, SpaFailure::RootFindingNonConvergence);
        assert_eq!(row.error_kind, Some(GwasErrorKind::SpaCorrectionFailed));
        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert_eq!(row.beta, row.score_beta);
        assert_eq!(row.beta, Some(score_beta));
        assert_eq!(row.result_status, ResultStatus::OkWithCaveat);
        assert_eq!(
            crate::entities::emitted_headline_p_value(
                row.p_value,
                &row.regression_type,
                row.error_kind,
            ),
            Some(row.p_value)
        );
        let details = row.error_details.expect("expected SPA failure details");
        assert!(
            details.contains("SPA failed: correction"),
            "details should include canonical SPA failure prefix"
        );
    }

    /// SPA fails, then Firth converges. The kind records the abandoned
    /// correction. The terminal test is Firth, so the Firth p is the headline.
    #[test]
    fn spa_failure_then_converged_firth_keeps_the_firth_headline() {
        use crate::entities::emitted_headline_p_value;

        let mut row = base_row();
        row.p_value = 0.01;
        row.score_p_value = Some(0.01);
        annotate_spa_failure(true, &mut row, SpaFailure::RootFindingNonConvergence);
        let firth_p = 0.004;
        let firth = crate::streaming_firth::StreamingFirthResult {
            beta: 0.4,
            standard_error: 0.1,
            p_value: firth_p,
            odds_ratio: 0.4_f64.exp(),
            chi_square: 8.0,
            converged: true,
        };
        let mut row = super::firth_path::firth_success_result(row, &firth);
        row.finalize_with_fisher_fallback(FisherHeadline::default());

        let expected_se = crate::headline_effect::firth_lrt_standard_error(0.4, 8.0, 0.1);
        assert_eq!(row.regression_type, RegressionType::FirthRegression);
        assert_eq!(row.standard_error, Some(expected_se));
        assert_eq!(row.error_kind, Some(GwasErrorKind::SpaCorrectionFailed));
        assert_eq!(row.p_value, firth_p);
        assert_eq!(row.firth_p_value, Some(firth_p));
        assert_eq!(row.result_status, ResultStatus::OkWithCaveat);
        assert_eq!(
            emitted_headline_p_value(row.p_value, &row.regression_type, row.error_kind),
            Some(firth_p)
        );
        assert!(row.neg_log10_p_value().is_some());
    }
}

#[cfg(test)]
mod disabled_firth_headline_tests {
    use super::*;
    use crate::entities::{GwasErrorKind, ResultStatus};
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::phenotype::PhenotypeBitmap;

    fn case_control(id: &str, n_cases: u32) -> PhenotypeBitmap {
        let mut cases = Bitmap::new();
        for idx in 0..n_cases {
            cases.add(idx);
        }
        PhenotypeBitmap {
            id: id.to_string(),
            cases,
            missing: Bitmap::new(),
        }
    }

    /// Common variant so the score p sits above a tight threshold, and a
    /// case-enriched variant so it sits below. Both run with Firth disabled.
    fn run(
        processor: &VectorizedBatchProcessor,
        variant_id: &str,
        case_hets: bool,
    ) -> AssociationResult {
        let n_samples = 40u32;
        let phenotype = case_control("phe_disabled", n_samples / 2);
        let mut variant = ETXRoaringGenotype::new(variant_id.to_string());
        if case_hets {
            for idx in 0..8u32 {
                variant.hets.add(idx);
            }
        } else {
            for idx in 0..n_samples {
                if idx % 2 == 0 {
                    variant.hets.add(idx);
                }
            }
        }
        crate::vectorized_batch_processor::null_model::precompute_null_models(
            processor,
            std::slice::from_ref(&phenotype),
        )
        .expect("null model");
        let sample_filter =
            empiroar_identity::sample_utils::SampleFilterBuilder::from_sample_count(n_samples);
        let mut results = processor
            .process_variants_with_sample_filter(
                &[variant],
                variant_selection::VariantSelection::all(1),
                std::slice::from_ref(&phenotype),
                &sample_filter,
                "all_samples",
            )
            .expect("process");
        results.pop().expect("one row")
    }

    fn processor(
        firth_threshold: f64,
        spa_pthresh: f64,
        spa_z_threshold: f64,
    ) -> VectorizedBatchProcessor {
        let n_samples = 40u32;
        let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("s{i}")).collect();
        let mut config = VectorizedBatchConfig {
            spa_enabled: true,
            spa_pthresh,
            spa_z_threshold,
            enable_firth_fallback: false,
            firth_pvalue_threshold: firth_threshold,
            ..VectorizedBatchConfig::default()
        };
        config.set_min_cell_count_threshold(0);
        config.fisher = config.fisher.with_sparse_fallback(0, 0.0);
        VectorizedBatchProcessorBuilder::new(
            sample_ids,
            config,
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(
            ndarray::Array2::<f64>::ones((n_samples as usize, 1)),
            Bitmap::from_range(0..n_samples),
        )
        .build()
        .expect("processor")
    }

    /// The Disabled arm withholds a forced SPA failure whose score p is
    /// below `--spa-pthresh`, including in the synthetic processor state with
    /// a Firth threshold of 0. A clean score row that never attempted SPA
    /// keeps its headline.
    #[test]
    fn disabled_arm_withdraws_a_failed_spa_row_below_the_spa_threshold() {
        // Firth is off in this processor. The SPA bar is 1, so a forced
        // failure whose score p is finite withholds.
        let failed_processor = processor(0.0, 1.0, 0.0);
        FORCED_SPA_FAILURE
            .with(|slot| slot.set(Some(crate::spa::SpaFailure::RootFindingNonConvergence)));
        let failed = run(&failed_processor, "chr1:1:A:G", true);
        let failed_score_p = failed.score_p_value.expect("score p");
        assert!(
            failed_score_p < 1.0,
            "the forced failure must sit below the SPA threshold"
        );
        assert_eq!(failed.regression_type, RegressionType::ScoreTest);
        assert_eq!(failed.error_kind, Some(GwasErrorKind::SpaCorrectionFailed));
        assert!(failed.p_value.is_nan(), "headline withheld");
        assert_eq!(failed.result_status, ResultStatus::Failed);
        assert!(failed.chi_square.is_some(), "terminal chi-square stays");
        assert!(failed.beta.is_some());
        assert!(failed.standard_error.is_some());
        assert!(failed.keeps_terminal_stats_without_headline());

        // A z bar no score statistic on this fixture can clear. SPA is not
        // attempted, so the score headline stays even though the score p is
        // below the SPA p-threshold stored on the config.
        let clean_processor = processor(0.0, 1.0, f64::MAX);
        let clean = run(&clean_processor, "chr1:2:A:G", false);
        assert_eq!(
            clean.error_kind, None,
            "z gate closed, so SPA was not tried"
        );
        assert!(clean.p_value.is_finite());
        assert_eq!(clean.p_value, clean.score_p_value.expect("score headline"));
        assert_eq!(clean.regression_type, RegressionType::ScoreTest);
        assert_eq!(clean.result_status, ResultStatus::Ok);

        // The SPA bar is closed for every finite score p. A forced failure
        // that the z gate still admitted keeps the score headline.
        let kept_processor = processor(1.0, 0.0, 0.0);
        FORCED_SPA_FAILURE
            .with(|slot| slot.set(Some(crate::spa::SpaFailure::RootFindingNonConvergence)));
        let kept = run(&kept_processor, "chr1:3:A:G", true);
        let kept_score_p = kept.score_p_value.expect("score p");
        assert!(kept_score_p.is_finite());
        assert!(
            !(kept_score_p < 0.0),
            "a finite score p is not below spa_pthresh 0"
        );
        assert_eq!(kept.regression_type, RegressionType::ScoreTest);
        assert_eq!(kept.error_kind, Some(GwasErrorKind::SpaCorrectionFailed));
        assert_eq!(kept.p_value, kept_score_p);
        assert_eq!(kept.result_status, ResultStatus::OkWithCaveat);
        assert!(kept.chi_square.is_some());
        assert!(!kept.keeps_terminal_stats_without_headline());

        // Equality at a realistic `--spa-pthresh` keeps the score headline.
        // The withhold is a strict `<`. A later `<=` would still pass the
        // bar-at-1 withhold and the bar-at-0 keep above. Probe first, with
        // the z gate open and Firth off, and do not leave a forced failure
        // set: a converged SPA still leaves the score p on the row.
        let probe = processor(0.0, 1.0, 0.0);
        let probed = run(&probe, "chr1:4:A:G", true);
        let score_p = probed.score_p_value.expect("score p");
        assert!(
            score_p.is_finite() && score_p > 0.0 && score_p < 1.0,
            "equality needs a realistic positive score p, got {score_p}"
        );

        // The bar is that exact score p, not a rounded neighbor and not 0.
        // Set the one-shot failure immediately before this run.
        let equal_processor = processor(0.0, score_p, 0.0);
        FORCED_SPA_FAILURE
            .with(|slot| slot.set(Some(crate::spa::SpaFailure::RootFindingNonConvergence)));
        let equal = run(&equal_processor, "chr1:4:A:G", true);
        let equal_score_p = equal.score_p_value.expect("score p");
        assert_eq!(
            equal_score_p, score_p,
            "the forced failure must reproduce the probed score p"
        );
        assert!(
            !(equal_score_p < score_p),
            "equality is not a strict miss of the SPA threshold"
        );
        assert_eq!(equal.regression_type, RegressionType::ScoreTest);
        assert_eq!(equal.error_kind, Some(GwasErrorKind::SpaCorrectionFailed));
        assert_eq!(equal.p_value, equal_score_p);
        assert_eq!(equal.result_status, ResultStatus::OkWithCaveat);
        assert!(equal.chi_square.is_some());
        assert!(!equal.keeps_terminal_stats_without_headline());
    }
}

#[cfg(test)]
mod extreme_spa_tail_tests {
    use super::*;
    use crate::results_repo::{gwas_results_schema, results_to_record_batch_with_schema};
    use crate::stats::P_FLOOR;
    use arrow::array::{Array, Float64Array};
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::phenotype::PhenotypeBitmap;

    const N_SAMPLES: u32 = 20_000;
    const N_CASES: u32 = 2_000;

    /// `-log10(Phi(r1) + Phi(r2))` at 50 digits (mpmath `ncdf`) over the f64
    /// saddlepoint `r = w + ln(v / w) / w` of each tail that
    /// `regenie_spa_ln_tail` computes for [`extreme_row`]:
    /// `r1 = -7.15232281170080171e1`, `r2 = -4.68949614235769729e1`
    /// (p ~ 2.47e-480).
    const EXTREME_SPA_NEG_LOG10_P: f64 = 479.607_033_763_056_8;

    /// 2,000 cases in 20,000, intercept-only covariates, SPA on, Firth off,
    /// `--spa-pthresh 0.05`. 400 of 500 ALT homozygotes and 1,124 of 6,000
    /// heterozygotes are cases: score chi-square ~3,000 at SPA separation
    /// ratio ~0.26, with both saddlepoint tails below the smallest positive
    /// f64.
    fn extreme_row() -> AssociationResult {
        let sample_ids: Vec<String> = (0..N_SAMPLES).map(|i| format!("s{i}")).collect();
        let config = VectorizedBatchConfig {
            spa_enabled: true,
            spa_pthresh: 0.05,
            spa_z_threshold: crate::vectorized_batch_processor::z_threshold_from_pvalue(0.05),
            enable_firth_fallback: false,
            ..VectorizedBatchConfig::default()
        };
        let processor = VectorizedBatchProcessorBuilder::new(
            sample_ids,
            config,
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(
            ndarray::Array2::<f64>::ones((N_SAMPLES as usize, 1)),
            Bitmap::from_range(0..N_SAMPLES),
        )
        .build()
        .expect("processor");
        let phenotype = PhenotypeBitmap {
            id: "phe_extreme".to_string(),
            cases: Bitmap::from_range(0..N_CASES),
            missing: Bitmap::new(),
        };
        let mut variant = ETXRoaringGenotype::new("chr1:1000:A:G".to_string());
        variant.encoded_homs.add_range(0..400);
        variant.encoded_homs.add_range(N_CASES..N_CASES + 100);
        variant.hets.add_range(400..1_524);
        variant.hets.add_range(N_CASES + 100..N_CASES + 4_976);

        crate::vectorized_batch_processor::null_model::precompute_null_models(
            &processor,
            std::slice::from_ref(&phenotype),
        )
        .expect("null model");
        let sample_filter =
            empiroar_identity::sample_utils::SampleFilterBuilder::from_sample_count(N_SAMPLES);
        let mut results = processor
            .process_variants_with_sample_filter(
                &[variant],
                variant_selection::VariantSelection::all(1),
                std::slice::from_ref(&phenotype),
                &sample_filter,
                "all_samples",
            )
            .expect("process");
        let row = results.pop().expect("one row");
        let chi_square = row.score_statistic.unwrap().powi(2) / row.score_variance.unwrap();
        assert!(chi_square > 1_500.0, "score chi-square {chi_square}");
        row
    }

    #[test]
    fn spa_tail_below_double_range_keeps_the_spa_headline_at_the_p_floor() {
        let row = extreme_row();
        assert_eq!(
            (row.regression_type.clone(), row.error_kind),
            (RegressionType::SPA, None),
            "error_details: {:?}",
            row.error_details
        );
        assert_eq!(row.p_value, P_FLOOR);
    }

    #[test]
    fn spa_tail_below_double_range_writes_p_and_log_space_neg_log10() {
        let row = extreme_row();
        let batch =
            results_to_record_batch_with_schema(std::slice::from_ref(&row), &gwas_results_schema())
                .expect("batch");
        let column = |name: &str| {
            let array = batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .clone();
            (!array.is_null(0)).then(|| array.value(0))
        };
        assert_eq!(column("p_value"), Some(P_FLOOR));
        let neg_log10_p = column("neg_log10_p_value").expect("neg_log10_p_value is written");
        assert!(
            neg_log10_p > 308.0
                && (neg_log10_p - EXTREME_SPA_NEG_LOG10_P).abs() <= 1e-9 * EXTREME_SPA_NEG_LOG10_P,
            "neg_log10_p_value {neg_log10_p} vs reference {EXTREME_SPA_NEG_LOG10_P}"
        );
    }
}

#[cfg(test)]
mod spa_runtime_tests {
    use super::variant_selection::VariantSelection;
    use super::*;
    use crate::vectorized_batch_processor::correction_bounds::expected_min_cell_count;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
    use empiroar_core::phenotype::PhenotypeBitmap;
    use empiroar_identity::sample_utils::SampleFilterBuilder;

    fn build_processor(
        n_samples: u32,
        spa_enabled: bool,
        enable_firth_fallback: bool,
        firth_pvalue_threshold: f64,
    ) -> VectorizedBatchProcessor {
        build_processor_with_z_threshold(
            n_samples,
            spa_enabled,
            enable_firth_fallback,
            firth_pvalue_threshold,
            0.0,
        )
    }

    fn build_processor_with_z_threshold(
        n_samples: u32,
        spa_enabled: bool,
        enable_firth_fallback: bool,
        firth_pvalue_threshold: f64,
        spa_z_threshold: f64,
    ) -> VectorizedBatchProcessor {
        let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("s{i}")).collect();
        let mut config = VectorizedBatchConfig {
            spa_enabled,
            spa_z_threshold,
            enable_firth_fallback,
            firth_pvalue_threshold,
            ..VectorizedBatchConfig::default()
        };
        config.set_min_cell_count_threshold(1);
        let covariates = ndarray::Array2::<f64>::ones((n_samples as usize, 1));
        VectorizedBatchProcessorBuilder::new(
            sample_ids,
            config,
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(covariates, croaring::Bitmap::from_range(0..n_samples))
        .build()
        .expect("processor init")
    }

    fn build_case_control_phenotype(id: &str, n_samples: u32) -> PhenotypeBitmap {
        build_case_control_phenotype_with_cases(id, n_samples / 2)
    }

    fn build_case_control_phenotype_with_cases(id: &str, n_cases: u32) -> PhenotypeBitmap {
        let mut cases = Bitmap::new();
        for idx in 0..n_cases {
            cases.add(idx);
        }
        PhenotypeBitmap {
            id: id.to_string(),
            cases,
            missing: Bitmap::new(),
        }
    }

    fn build_variant() -> ETXRoaringGenotype {
        let mut variant = ETXRoaringGenotype::new("chr1:4200:A:G".to_string());
        for idx in [0u32, 1, 2, 10, 11, 12, 30, 31] {
            variant.hets.add(idx);
        }
        variant
    }

    fn run_single(
        processor: &VectorizedBatchProcessor,
        phenotype: &PhenotypeBitmap,
        variant: ETXRoaringGenotype,
        n_samples: u32,
    ) -> AssociationResult {
        crate::vectorized_batch_processor::null_model::precompute_null_models(
            processor,
            std::slice::from_ref(phenotype),
        )
        .expect("null model precompute");
        let sample_filter = SampleFilterBuilder::from_sample_count(n_samples);
        let mut results = processor
            .process_variants_with_sample_filter(
                &[variant],
                VariantSelection::all(1),
                std::slice::from_ref(phenotype),
                &sample_filter,
                "all_samples",
            )
            .expect("process variants");
        assert_eq!(results.len(), 1);
        results.pop().expect("single result")
    }

    #[test]
    fn spa_enabled_attempts_runtime_correction_path() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa", n_samples);
        let variant = build_variant();

        let mut enabled_processor = build_processor(n_samples, true, false, 0.05);
        enabled_processor.disable_correction_bounds_for_test();
        let enabled_row = run_single(&enabled_processor, &phenotype, variant.clone(), n_samples);

        let disabled_processor = build_processor(n_samples, false, false, 0.05);
        let disabled_row = run_single(&disabled_processor, &phenotype, variant, n_samples);

        assert!(disabled_row.spa_p_value.is_none());
        assert!(
            enabled_row.spa_p_value.is_some()
                || enabled_row.error_kind == Some(GwasErrorKind::SpaCorrectionFailed),
            "SPA-enabled path should either emit SPA p-value or annotate SPA failure",
        );
        assert_spa_headline_row(&enabled_row);
    }

    /// A forced score `Err` is the only way into this arm:
    /// `compute_score_directly_from_bitmaps` does not return `Err`.
    /// `score_computation` emits Fisher with a null headline both inside and
    /// outside the ceilings, with and without the companion.
    #[test]
    fn a_score_computation_error_emits_fisher_inside_and_outside_the_ceilings() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_score_err", n_samples);
        let inside = || {
            let mut variant = ETXRoaringGenotype::new("chr1:4301:A:G".to_string());
            variant.hets.add(20);
            variant
        };
        let outside = || {
            let mut variant = ETXRoaringGenotype::new("chr1:4302:A:G".to_string());
            for idx in 0..n_samples {
                if idx % 2 == 0 {
                    variant.hets.add(idx);
                }
            }
            variant
        };
        let processor = |companion: bool, mac_ceiling: u32| {
            let mut processor = build_processor(n_samples, false, true, 1.0);
            processor.set_min_cell_count_threshold_for_test(0);
            processor.set_fet_max_mac_for_test(mac_ceiling);
            processor.set_fet_max_emcc_for_test(0.5);
            if companion {
                processor.set_fe_score_row_mode_for_test(FeScoreRowMode::Always);
            }
            processor
        };
        let assert_fisher = |row: &AssociationResult, companion: bool| {
            let expected = empiroar_regression::fast_fisher_exact_p_value(
                row.table.n_alt_cases as i32,
                row.table.n_ref_cases as i32,
                row.table.n_alt_controls as i32,
                row.table.n_ref_controls as i32,
            );
            assert!(expected.is_finite(), "Fisher p {expected}");
            assert_eq!(row.regression_type, RegressionType::FisherExact);
            assert_eq!(row.error_kind, Some(GwasErrorKind::ScoreComputation));
            assert_eq!(
                row.fisher_route,
                Some(crate::entities::FisherRoute::FailedFit)
            );
            assert_eq!(row.fe_p_value, Some(expected));
            assert_eq!(row.result_status, ResultStatus::Failed);
            assert_eq!(
                crate::entities::emitted_headline_p_value(
                    row.p_value,
                    &row.regression_type,
                    row.error_kind,
                ),
                None,
                "ScoreComputation describes FisherExact, so the headline is blank"
            );
            let details = row.error_details.as_deref().expect("score error details");
            assert!(details.contains("singular information matrix"), "{details}");
            if companion {
                assert_eq!(row.fe_p_value, Some(expected));
            }
        };

        for companion in [false, true] {
            let inside_processor = processor(companion, 100);
            inside_processor.force_score_computation_error_for_test("singular information matrix");
            let row = run_single(&inside_processor, &phenotype, inside(), n_samples);
            assert!(
                row.table.minor_allele_count() <= 100
                    && crate::vectorized_batch_processor::correction_bounds::expected_min_cell_count(
                        row.table.n,
                        row.table.n_cases,
                        row.table.n_alt_alleles,
                    ) <= 0.5,
                "inside fixture must meet both ceilings: {:?}",
                row.table
            );
            assert_fisher(&row, companion);

            let outside_processor = processor(companion, 0);
            outside_processor.force_score_computation_error_for_test("singular information matrix");
            let row = run_single(&outside_processor, &phenotype, outside(), n_samples);
            let outside_emcc =
                crate::vectorized_batch_processor::correction_bounds::expected_min_cell_count(
                    row.table.n,
                    row.table.n_cases,
                    row.table.n_alt_alleles,
                );
            assert!(
                outside_emcc > 0.5,
                "outside fixture EMCC {outside_emcc} must miss the ceiling, and MAC ceiling 0 disables the route"
            );
            assert_fisher(&row, companion);
        }
    }

    /// One control carrier: score-set MAC 1 and expected min cell 0.5. Both
    /// live ceilings are breached, so Fisher replaces SPA.
    #[test]
    fn both_ceilings_breached_emits_fisher() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_both", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4201:A:G".to_string());
        variant.hets.add(20);

        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let row = run_single(&processor, &phenotype, variant, n_samples);

        let expected =
            expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
        assert!((expected - 0.5).abs() < 1e-12, "EMCC {expected}");
        assert_eq!(row.table.minor_allele_count(), 1);
        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(row.p_value, row.fe_p_value.expect("fisher p"));
        assert!(row.p_value.is_finite());
        assert!(row.score_p_value.unwrap().is_finite());
        assert!(row.score_beta.is_some());
        assert!(row.score_odds_ratio.is_some());
        assert!(row.spa_p_value.is_none());
        assert_eq!(
            row.error_kind,
            Some(GwasErrorKind::RegressionSkippedLowSampleBound)
        );
        assert_eq!(row.result_status, ResultStatus::OkWithCaveat);
        assert_eq!(
            row.error_details.as_deref(),
            Some(
                "Regression skipped: low sample bound (spa skipped: effective MAC 1 <= --fet-max-mac 100; expected min cell count 0.500000 <= --fet-max-emcc 3)"
            )
        );
        assert_fisher_headline_effect(&row);
    }

    /// Four control-only heterozygotes: MAC 4 is inside 100, but the expected
    /// cell 2.0 is over an EMCC ceiling of 1.5, so SPA is attempted.
    #[test]
    fn mac_below_ceiling_with_expected_cell_at_least_one_attempts_spa() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_mac4", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4213:A:G".to_string());
        for idx in [20u32, 21, 22, 23] {
            variant.hets.add(idx);
        }
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_emcc_for_test(1.5);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        let expected =
            expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
        assert!((expected - 2.0).abs() < 1e-12, "EMCC {expected}");
        assert_eq!(row.table.minor_allele_count(), 4);
        assert!(
            row.regression_type == RegressionType::SPA
                || row.error_kind == Some(GwasErrorKind::SpaCorrectionFailed),
            "MAC 4 with EMCC 2.0 over ceiling 1.5 must attempt SPA, got {:?} {:?}",
            row.regression_type,
            row.error_kind
        );
    }

    /// One control carrier has MAC 1 and EMCC 0.5. Ceilings of exactly 1 and
    /// 0.5 cover that row, so Fisher replaces SPA.
    #[test]
    fn a_row_on_both_ceilings_takes_fisher() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_mac_holds", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4214:A:G".to_string());
        variant.hets.add(20);
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_mac_for_test(1);
        processor.set_fet_max_emcc_for_test(0.5);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.minor_allele_count(), 1);
        let expected =
            expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
        assert!((expected - 0.5).abs() < 1e-12, "EMCC {expected}");
        assert_eq!(
            row.regression_type,
            RegressionType::FisherExact,
            "MAC 1 and EMCC 0.5 on both inclusive ceilings must take Fisher"
        );
    }

    /// Either ceiling at 0 disarms the fallback on a row that would otherwise
    /// trigger. The other ceiling stays at the live default.
    #[test]
    fn either_ceiling_zero_attempts_spa() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_zero_ceiling", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4215:A:G".to_string());
        variant.hets.add(20);

        let mut mac_off = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        mac_off.set_min_cell_count_threshold_for_test(0);
        mac_off.set_fet_max_mac_for_test(0);
        let mac_off_row = run_single(&mac_off, &phenotype, variant.clone(), n_samples);
        assert!(
            mac_off_row.regression_type == RegressionType::SPA
                || mac_off_row.error_kind == Some(GwasErrorKind::SpaCorrectionFailed),
            "MAC ceiling 0 must attempt SPA, got {:?} {:?}",
            mac_off_row.regression_type,
            mac_off_row.error_kind
        );

        let mut emcc_off = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        emcc_off.set_min_cell_count_threshold_for_test(0);
        emcc_off.set_fet_max_emcc_for_test(0.0);
        let emcc_off_row = run_single(&emcc_off, &phenotype, variant, n_samples);
        assert!(
            emcc_off_row.regression_type == RegressionType::SPA
                || emcc_off_row.error_kind == Some(GwasErrorKind::SpaCorrectionFailed),
            "EMCC ceiling 0 must attempt SPA, got {:?} {:?}",
            emcc_off_row.regression_type,
            emcc_off_row.error_kind
        );
    }

    /// Ten cases in 40 samples, one control alternate homozygote. That genotype
    /// is two ALT alleles, so the expected cell is 0.5. Both live ceilings are
    /// breached. At 50% prevalence the same homozygote has expected cell 1.0
    /// and would attempt SPA.
    #[test]
    fn alternate_homozygote_counts_as_two_alleles_and_emits_fisher() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_spa_hom_skip", 10);
        let mut variant = ETXRoaringGenotype::new("chr1:4216:A:G".to_string());
        variant.encoded_homs.add(20);
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.n_alt_alleles, 2);
        let expected =
            expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
        assert!((expected - 0.5).abs() < 1e-12, "EMCC {expected}");
        assert_eq!(row.regression_type, RegressionType::FisherExact);
        let details = row.error_details.as_deref().expect("skip details");
        assert!(
            details.contains("effective MAC 2 <= --fet-max-mac 100"),
            "{details}"
        );
    }

    /// Same homozygote, MAC ceiling 1. The allele count 2 is over it, so SPA
    /// is attempted although the expected cell is 0.5.
    #[test]
    fn alternate_homozygote_over_the_mac_ceiling_attempts_spa() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_spa_hom_holds", 10);
        let mut variant = ETXRoaringGenotype::new("chr1:4217:A:G".to_string());
        variant.encoded_homs.add(20);
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_mac_for_test(1);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.n_alt_alleles, 2);
        assert!(
            row.regression_type == RegressionType::SPA
                || row.error_kind == Some(GwasErrorKind::SpaCorrectionFailed),
            "MAC 2 is over ceiling 1, got {:?} {:?}",
            row.regression_type,
            row.error_kind
        );
    }

    /// Both solvers are constructed. The SPA Fisher skip is terminal, so Firth
    /// does not replace the headline.
    #[test]
    fn spa_fisher_skip_returns_before_firth() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_before_firth", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4218:A:G".to_string());
        variant.hets.add(20);
        let mut processor = build_processor_with_z_threshold(n_samples, true, true, 1.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(
            row.error_kind,
            Some(GwasErrorKind::RegressionSkippedLowSampleBound)
        );
        assert!(row.firth_p_value.is_none());
        assert_fisher_headline_effect(&row);
    }

    fn assert_fisher_headline_effect(row: &AssociationResult) {
        let contingency_or = row.table.odds_ratio();
        assert_eq!(row.contingency_odds_ratio, contingency_or);
        assert_eq!(row.odds_ratio(), contingency_or);
        assert!(row.standard_error.is_none());
        assert!(row.chi_square.is_none());
        assert_eq!(row.beta, contingency_or.map(|or| or.ln()));
        assert!(row.score_beta.is_some(), "score beta stays for audit");
    }

    /// Same skip with a companion Fisher already on the row. The headline
    /// equals that value, so the skip does not replace a precomputed number.
    #[test]
    fn spa_fisher_fallback_reuses_a_companion_fisher_value() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_reuse", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4203:A:G".to_string());
        variant.hets.add(20);
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fe_score_row_mode_for_test(FeScoreRowMode::Always);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        let fe = row.fe_p_value.expect("companion fisher");
        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(row.p_value, fe);
        assert_eq!(
            row.error_kind,
            Some(GwasErrorKind::RegressionSkippedLowSampleBound)
        );
        assert_eq!(row.result_status, ResultStatus::OkWithCaveat);
    }

    /// Bit-exact, except that any two NaNs are equal.
    fn same_float(a: Option<f64>, b: Option<f64>) -> bool {
        match (a, b) {
            (Some(a), Some(b)) => a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            (a, b) => a.is_none() && b.is_none(),
        }
    }

    fn table_counts(table: &BinaryContingencyTable) -> [u32; 11] {
        [
            table.n_alt_cases,
            table.n_alt_controls,
            table.n_ref_cases,
            table.n_ref_controls,
            table.n,
            table.n_cases,
            table.n_controls,
            table.n_alt_alleles,
            table.n_ref_alleles,
            table.min_cell_count,
            table.n_gt_missing,
        ]
    }

    /// Every written column, through the writer's own materialization of the
    /// full schema, so a new column is covered when it is published. Arrow
    /// compares float values bit-exactly.
    fn assert_same_written_columns(declined: &AssociationResult, disarmed: &AssociationResult) {
        let schema = crate::results_repo::gwas_results_schema();
        let batch = |row: &AssociationResult| {
            crate::results_repo::results_to_record_batch_with_schema(
                std::slice::from_ref(row),
                &schema,
            )
            .expect("record batch")
        };
        let (declined, disarmed) = (batch(declined), batch(disarmed));
        for (index, field) in schema.fields().iter().enumerate() {
            let (declined, disarmed) = (declined.column(index), disarmed.column(index));
            assert!(
                declined == disarmed,
                "column {}: {declined:?} vs {disarmed:?}",
                field.name()
            );
        }
    }

    /// Every output a declined row must share with the row its disarmed or
    /// threshold-0 twin writes: the written columns, and the in-memory fields
    /// behind them that no column carries verbatim.
    fn assert_same_headline(declined: &AssociationResult, disarmed: &AssociationResult) {
        assert_same_written_columns(declined, disarmed);
        let widen = |value: Option<f32>| value.map(f64::from);
        let floats = [
            ("p_value", Some(declined.p_value), Some(disarmed.p_value)),
            (
                "score_p_value",
                declined.score_p_value,
                disarmed.score_p_value,
            ),
            (
                "firth_p_value",
                declined.firth_p_value,
                disarmed.firth_p_value,
            ),
            ("spa_p_value", declined.spa_p_value, disarmed.spa_p_value),
            ("fe_p_value", declined.fe_p_value, disarmed.fe_p_value),
            ("beta", widen(declined.beta), widen(disarmed.beta)),
            (
                "standard_error",
                widen(declined.standard_error),
                widen(disarmed.standard_error),
            ),
            ("chi_square", declined.chi_square, disarmed.chi_square),
            (
                "score_statistic",
                declined.score_statistic,
                disarmed.score_statistic,
            ),
            (
                "score_variance",
                declined.score_variance,
                disarmed.score_variance,
            ),
            (
                "score_beta",
                widen(declined.score_beta),
                widen(disarmed.score_beta),
            ),
            (
                "firth_beta",
                widen(declined.firth_beta),
                widen(disarmed.firth_beta),
            ),
            (
                "score_odds_ratio",
                widen(declined.score_odds_ratio),
                widen(disarmed.score_odds_ratio),
            ),
            (
                "firth_odds_ratio",
                widen(declined.firth_odds_ratio),
                widen(disarmed.firth_odds_ratio),
            ),
            (
                "contingency_odds_ratio",
                widen(declined.contingency_odds_ratio),
                widen(disarmed.contingency_odds_ratio),
            ),
        ];
        for (field, declined, disarmed) in floats {
            assert!(
                same_float(declined, disarmed),
                "{field}: {declined:?} vs {disarmed:?}"
            );
        }
        assert_eq!(declined.regression_type, disarmed.regression_type);
        assert_eq!(declined.error_kind, disarmed.error_kind);
        assert_eq!(declined.error_details, disarmed.error_details);
        assert_eq!(declined.result_status, disarmed.result_status);
        assert_eq!(declined.forced_firth, disarmed.forced_firth);
        assert_eq!(
            declined.forced_firth_attempted,
            disarmed.forced_firth_attempted
        );
        assert_eq!(declined.genotype_recoded, disarmed.genotype_recoded);
        assert_eq!(declined.reoriented, disarmed.reoriented);
        assert_eq!(table_counts(&declined.table), table_counts(&disarmed.table));
    }

    /// The row `spa_fisher_fallback_reuses_a_companion_fisher_value` skips to
    /// Fisher. When the policy declines that skip, SPA runs exactly as it does
    /// with the fallback disarmed.
    #[test]
    fn a_declined_spa_fisher_skip_runs_spa() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_declined", n_samples);
        let variant = || {
            let mut variant = ETXRoaringGenotype::new("chr1:4219:A:G".to_string());
            variant.hets.add(20);
            variant
        };
        let processor = |configure: fn(&mut VectorizedBatchProcessor)| {
            let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
            processor.set_min_cell_count_threshold_for_test(0);
            configure(&mut processor);
            run_single(&processor, &phenotype, variant(), n_samples)
        };
        let live = processor(|_| {});
        let declined = processor(|p| p.decline_every_fisher_opportunity_for_test());
        let disarmed = processor(|p| p.set_fet_max_mac_for_test(0));

        assert_eq!(live.regression_type, RegressionType::FisherExact);
        assert_ne!(declined.regression_type, RegressionType::FisherExact);
        assert_same_headline(&declined, &disarmed);
    }

    /// The Firth counterpart: a declined ceiling skip attempts Firth as a
    /// disarmed fallback does.
    #[test]
    fn a_declined_firth_fisher_skip_runs_firth() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_firth_declined", n_samples);
        let variant = || {
            let mut variant = ETXRoaringGenotype::new("chr1:4220:A:G".to_string());
            variant.hets.add(20);
            variant
        };
        let processor = |configure: fn(&mut VectorizedBatchProcessor)| {
            let mut processor = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
            processor.set_min_cell_count_threshold_for_test(0);
            configure(&mut processor);
            run_single(&processor, &phenotype, variant(), n_samples)
        };
        let live = processor(|_| {});
        let declined = processor(|p| p.decline_every_fisher_opportunity_for_test());
        let disarmed = processor(|p| p.set_fet_max_mac_for_test(0));

        assert_eq!(live.regression_type, RegressionType::FisherExact);
        assert_ne!(declined.regression_type, RegressionType::FisherExact);
        assert_same_headline(&declined, &disarmed);
    }

    /// The genotype is called on 8 of 40 samples, below the regression floor
    /// of ten, so the live route writes Fisher. Declined, the same row runs
    /// the score test.
    #[test]
    fn a_declined_few_sample_row_runs_the_score_test() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_few_declined", n_samples);
        let variant = || {
            let mut variant = ETXRoaringGenotype::new("chr1:4224:A:G".to_string());
            for idx in [0u32, 1, 20, 21] {
                variant.hets.add(idx);
            }
            for idx in (4..20).chain(24..n_samples) {
                variant.missings.add(idx);
            }
            variant
        };
        let processor = |configure: fn(&mut VectorizedBatchProcessor)| {
            let mut processor = build_processor(n_samples, false, false, 0.0);
            processor.set_min_cell_count_threshold_for_test(0);
            configure(&mut processor);
            run_single(&processor, &phenotype, variant(), n_samples)
        };
        let live = processor(|_| {});
        let declined = processor(|p| p.decline_every_fisher_opportunity_for_test());

        assert_eq!(live.regression_type, RegressionType::FisherExact);
        assert_eq!(
            live.error_kind,
            Some(GwasErrorKind::FisherFallbackInsufficientSamplesForRegression)
        );
        assert_eq!(declined.regression_type, RegressionType::ScoreTest);
        assert_eq!(declined.error_kind, None);
        assert!(declined.p_value.is_finite());
        assert_eq!(declined.score_p_value, Some(declined.p_value));
    }

    /// Every called cell is below a threshold of 25, so the live route
    /// writes Fisher. Declined, the row equals the one a threshold of 0
    /// scores.
    #[test]
    fn a_declined_low_cell_row_runs_the_score_test() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_low_cell_declined", n_samples);
        let processor = |configure: fn(&mut VectorizedBatchProcessor)| {
            let mut processor = build_processor(n_samples, false, false, 0.0);
            configure(&mut processor);
            run_single(&processor, &phenotype, build_variant(), n_samples)
        };
        let live = processor(|p| p.set_min_cell_count_threshold_for_test(25));
        let declined = processor(|p| {
            p.set_min_cell_count_threshold_for_test(25);
            p.decline_every_fisher_opportunity_for_test();
        });
        let disarmed = processor(|p| p.set_min_cell_count_threshold_for_test(0));

        assert!(live.table.min_cell_count < 25);
        assert_eq!(live.regression_type, RegressionType::FisherExact);
        assert_eq!(live.error_kind, None);
        assert_eq!(live.result_status, crate::ResultStatus::Ok);
        assert_eq!(
            live.error_details,
            Some(format!(
                "Fisher's exact: called min cell count {} < --fet-min-cell-count 25",
                live.table.min_cell_count
            ))
        );
        assert_eq!(declined.regression_type, RegressionType::ScoreTest);
        assert_same_headline(&declined, &disarmed);
    }

    /// A covariate equal to the dosage leaves the score test no information,
    /// so the score row fails with a NaN headline. Under the `Always`
    /// companion the row carries a finite `fe_p_value`, which the live
    /// finalize step promotes inside the ceilings (EMCC 3.5 needs a ceiling
    /// of 4). Declined, the failed score row is written.
    #[test]
    fn a_declined_failed_score_row_keeps_its_companion_off_the_headline() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_failed_fit_declined", n_samples);
        let carriers = [0u32, 1, 2, 3, 20, 21, 22];
        let variant = || {
            let mut variant = ETXRoaringGenotype::new("chr1:4225:A:G".to_string());
            for idx in carriers {
                variant.hets.add(idx);
            }
            variant
        };
        let processor = |configure: fn(&mut VectorizedBatchProcessor)| {
            let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("s{i}")).collect();
            let mut covariates = ndarray::Array2::<f64>::ones((n_samples as usize, 2));
            for idx in 0..n_samples {
                covariates[[idx as usize, 1]] = f64::from(u8::from(carriers.contains(&idx)));
            }
            let mut config = VectorizedBatchConfig {
                fe_score_row_mode: FeScoreRowMode::Always,
                ..VectorizedBatchConfig::default()
            };
            config.set_min_cell_count_threshold(0);
            let mut processor = VectorizedBatchProcessorBuilder::new(
                sample_ids,
                config,
                std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
                DatasetGenotypeCoding::STANDARD,
            )
            .with_covariates(covariates, croaring::Bitmap::from_range(0..n_samples))
            .build()
            .expect("processor init");
            processor.set_fet_max_emcc_for_test(4.0);
            configure(&mut processor);
            run_single(&processor, &phenotype, variant(), n_samples)
        };
        let live = processor(|_| {});
        let declined = processor(|p| p.decline_every_fisher_opportunity_for_test());

        assert_eq!(live.regression_type, RegressionType::FisherExact);
        assert_eq!(
            live.error_kind,
            Some(GwasErrorKind::ScoreInsufficientInformation)
        );
        assert_eq!(live.p_value, live.fe_p_value.expect("companion"));

        assert_eq!(declined.regression_type, RegressionType::ScoreTest);
        assert_eq!(
            declined.error_kind,
            Some(GwasErrorKind::ScoreInsufficientInformation)
        );
        assert!(declined.p_value.is_nan());
        assert_eq!(declined.fe_p_value, live.fe_p_value);
        assert_eq!(declined.result_status, ResultStatus::Failed);

        // Under the live EMCC ceiling of 3 the row (EMCC 3.5) is outside, so
        // the policy declines it like the declining rule set does.
        let outside =
            processor(|p| p.set_fet_max_emcc_for_test(crate::run::defaults::GWAS_FET_MAX_EMCC));
        assert_eq!(outside.regression_type, RegressionType::ScoreTest);
        assert!(outside.p_value.is_nan());
        assert_eq!(outside.fe_p_value, live.fe_p_value);
        assert_eq!(outside.result_status, ResultStatus::Failed);
    }

    /// One control heterozygote. MAC 1 and EMCC 0.5 both breach the live
    /// Firth ceilings, so the fit is not attempted and the headline is Fisher.
    #[test]
    fn firth_both_ceilings_breached_emits_fisher() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_firth_both", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4204:A:G".to_string());
        variant.hets.add(20);
        let mut processor = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.n_alt_alleles, 1);
        let expected =
            expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
        assert!((expected - 0.5).abs() < 1e-12, "EMCC {expected}");
        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(row.p_value, row.fe_p_value.expect("fisher p"));
        assert!(row.firth_p_value.is_none());
        assert_eq!(
            row.error_kind,
            Some(GwasErrorKind::RegressionSkippedLowSampleBound)
        );
        assert_eq!(row.result_status, ResultStatus::OkWithCaveat);
        let details = row.error_details.as_deref().expect("skip details");
        assert!(
            details.contains("firth skipped: effective MAC 1 <= --fet-max-mac 100"),
            "{details}"
        );
        assert!(
            details.contains("expected min cell count 0.500000 <= --fet-max-emcc 3"),
            "{details}"
        );
        assert_fisher_headline_effect(&row);
    }

    /// Four control heterozygotes. MAC 4 is inside 100, and the expected cell
    /// 2.0 is over an EMCC ceiling of 1.5, so Firth is attempted.
    #[test]
    fn firth_mac_below_ceiling_with_expected_cell_at_least_one_attempts_firth() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_firth_mac4", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4205:A:G".to_string());
        for idx in [20u32, 21, 22, 23] {
            variant.hets.add(idx);
        }
        let mut processor = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_emcc_for_test(1.5);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.n_alt_alleles, 4);
        let expected =
            expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
        assert!((expected - 2.0).abs() < 1e-12, "EMCC {expected}");
        assert_ne!(
            row.error_kind,
            Some(GwasErrorKind::RegressionSkippedLowSampleBound),
            "details {:?} table {:?}",
            row.error_details,
            row.table
        );
        assert!(
            row.regression_type == RegressionType::FirthRegression
                || row
                    .error_kind
                    .is_some_and(|kind| kind.serde_name().starts_with("firth_")),
            "one holding ceiling must attempt Firth, got {:?} {:?}",
            row.regression_type,
            row.error_kind
        );
    }

    /// Same one-carrier row with either Firth ceiling at 0. The fallback is
    /// disarmed, so Firth is attempted.
    #[test]
    fn firth_either_ceiling_zero_attempts_firth() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_firth_off", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4219:A:G".to_string());
        variant.hets.add(20);
        let mut mac_off = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        mac_off.set_min_cell_count_threshold_for_test(0);
        mac_off.set_fet_max_mac_for_test(0);
        let mac_row = run_single(&mac_off, &phenotype, variant.clone(), n_samples);
        assert_ne!(
            mac_row.error_kind,
            Some(GwasErrorKind::RegressionSkippedLowSampleBound)
        );
        assert!(
            mac_row.regression_type == RegressionType::FirthRegression
                || mac_row
                    .error_kind
                    .is_some_and(|kind| kind.serde_name().starts_with("firth_")),
            "MAC ceiling 0 must attempt Firth, got {:?} {:?}",
            mac_row.regression_type,
            mac_row.error_kind
        );
        let mut emcc_off = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        emcc_off.set_min_cell_count_threshold_for_test(0);
        emcc_off.set_fet_max_emcc_for_test(0.0);
        let emcc_row = run_single(&emcc_off, &phenotype, variant, n_samples);
        assert_ne!(
            emcc_row.error_kind,
            Some(GwasErrorKind::RegressionSkippedLowSampleBound)
        );
        assert!(
            emcc_row.regression_type == RegressionType::FirthRegression
                || emcc_row
                    .error_kind
                    .is_some_and(|kind| kind.serde_name().starts_with("firth_")),
            "EMCC ceiling 0 must attempt Firth, got {:?} {:?}",
            emcc_row.regression_type,
            emcc_row.error_kind
        );
    }

    /// One alternate homozygote is two ALT alleles. Both live ceilings are
    /// breached, so Firth is not attempted.
    #[test]
    fn firth_alternate_homozygote_counts_as_two_alleles_and_emits_fisher() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_firth_hom", 10);
        let mut variant = ETXRoaringGenotype::new("chr1:4220:A:G".to_string());
        variant.encoded_homs.add(20);
        let mut processor = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.n_alt_alleles, 2);
        assert_eq!(row.regression_type, RegressionType::FisherExact);
        let details = row.error_details.as_deref().expect("skip details");
        assert!(
            details.contains("effective MAC 2 <= --fet-max-mac 100"),
            "{details}"
        );
    }

    /// Same homozygote with a MAC ceiling of 1, below its allele count 2. The
    /// expected cell is 0.5, inside its ceiling, and Firth is attempted.
    #[test]
    fn firth_allele_count_over_the_mac_ceiling_attempts_firth() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_firth_hom_eq", 10);
        let mut variant = ETXRoaringGenotype::new("chr1:4221:A:G".to_string());
        variant.encoded_homs.add(20);
        let mut processor = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_mac_for_test(1);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.n_alt_alleles, 2);
        assert!(
            row.regression_type == RegressionType::FirthRegression
                || row
                    .error_kind
                    .is_some_and(|kind| kind.serde_name().starts_with("firth_")),
            "MAC 2 is over ceiling 1, got {:?} {:?}",
            row.regression_type,
            row.error_kind
        );
    }

    /// Five control-only heterozygotes. Called MCC is 0 and the expected cell
    /// 2.5 is over an EMCC ceiling of 2, so SPA is attempted.
    #[test]
    fn zero_called_cell_with_expected_cell_at_least_one_attempts_spa() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_mcc0", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4206:A:G".to_string());
        for idx in [20u32, 21, 22, 23, 24] {
            variant.hets.add(idx);
        }
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_emcc_for_test(2.0);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.min_cell_count, 0);
        let expected =
            expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
        assert!(expected >= 1.0, "EMCC {expected}");
        assert!(
            row.regression_type == RegressionType::SPA
                || row.error_kind == Some(GwasErrorKind::SpaCorrectionFailed),
            "a zero called cell with EMCC >= 1 must attempt SPA, got {:?} {:?}",
            row.regression_type,
            row.error_kind
        );
    }

    /// One case carrier and four control carriers. EMCC 2.5 is over an EMCC
    /// ceiling of 2, so SPA is attempted. The contingency
    /// odds ratio stays finite for the audit columns.
    #[test]
    fn finite_contingency_odds_ratio_does_not_skip_spa_when_emcc_holds() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_finite_or", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4207:A:G".to_string());
        for idx in [0u32, 20, 21, 22, 23] {
            variant.hets.add(idx);
        }
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_emcc_for_test(2.0);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.min_cell_count, 1);
        assert!(row
            .table
            .odds_ratio()
            .is_some_and(|or| or.is_finite() && or > 0.0));
        assert!(
            row.regression_type == RegressionType::SPA
                || row.error_kind == Some(GwasErrorKind::SpaCorrectionFailed),
            "EMCC 2.5 over ceiling 2 must attempt SPA, got {:?} {:?}",
            row.regression_type,
            row.error_kind
        );
    }

    /// Five control-only heterozygotes. Called MCC is 0 and the expected cell
    /// 2.5 is over an EMCC ceiling of 2, so Firth is attempted.
    #[test]
    fn firth_zero_called_cell_with_expected_cell_at_least_one_attempts_firth() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_firth_mcc0", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4208:A:G".to_string());
        for idx in [20u32, 21, 22, 23, 24] {
            variant.hets.add(idx);
        }
        let mut processor = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_emcc_for_test(2.0);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.min_cell_count, 0);
        let expected =
            expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
        assert!(expected >= 1.0, "EMCC {expected}");
        assert_ne!(
            row.error_kind,
            Some(GwasErrorKind::RegressionSkippedLowSampleBound),
            "a zero called cell is not a Firth ceiling, got {:?}",
            row.error_details
        );
        assert!(
            row.regression_type == RegressionType::FirthRegression
                || row
                    .error_kind
                    .is_some_and(|kind| kind.serde_name().starts_with("firth_")),
            "EMCC above 1 must attempt Firth, got {:?} {:?}",
            row.regression_type,
            row.error_kind
        );
    }

    /// One case carrier and one control carrier. Called MCC is 1 and the
    /// expected min allele cell 1.0 is over an EMCC ceiling of 0.5, so SPA is
    /// attempted.
    #[test]
    fn expected_cell_over_the_ceiling_attempts_spa() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_emcc", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4209:A:G".to_string());
        variant.hets.add(0);
        variant.hets.add(20);
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_emcc_for_test(0.5);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.min_cell_count, 1);
        assert_eq!(row.table.n_cases, 20);
        assert_eq!(row.table.n_alt_alleles, 2);
        let expected =
            expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
        assert!((expected - 1.0).abs() < 1e-12, "EMCC {expected}");
        assert!(
            row.regression_type == RegressionType::SPA
                || row.error_kind == Some(GwasErrorKind::SpaCorrectionFailed),
            "EMCC 1.0 over ceiling 0.5 must attempt SPA, got {:?} {:?}",
            row.regression_type,
            row.error_kind
        );
    }

    /// Two control-only carriers. MAC 2 is inside 100 and the expected cell is
    /// 1.0. An EMCC ceiling of 0.5 attempts Firth; a ceiling of exactly 1.0
    /// covers the row and emits Fisher.
    #[test]
    fn firth_expected_cell_equal_to_the_ceiling_takes_fisher() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_firth_emcc", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4210:A:G".to_string());
        variant.hets.add(20);
        variant.hets.add(21);
        let mut processor = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_emcc_for_test(0.5);
        let row = run_single(&processor, &phenotype, variant.clone(), n_samples);
        let expected =
            expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
        assert!((expected - 1.0).abs() < 1e-12, "EMCC {expected}");
        assert_ne!(
            row.error_kind,
            Some(GwasErrorKind::RegressionSkippedLowSampleBound)
        );

        processor.set_fet_max_emcc_for_test(1.0);
        let skipped = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(skipped.regression_type, RegressionType::FisherExact);
        assert!(skipped.firth_p_value.is_none());
        let details = skipped.error_details.as_deref().expect("skip details");
        assert!(
            details.contains("expected min cell count 1.000000 <= --fet-max-emcc 1"),
            "{details}"
        );
        assert_fisher_headline_effect(&skipped);
    }

    /// The z gate is closed on a one-carrier row that would otherwise trigger.
    /// The fallback is not consulted and the headline stays the score test.
    #[test]
    fn closed_z_gate_stays_score_test() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_above", n_samples);
        let mut variant = ETXRoaringGenotype::new("chr1:4207:A:G".to_string());
        variant.hets.add(20);
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, f64::MAX);
        processor.set_min_cell_count_threshold_for_test(0);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.minor_allele_count(), 1);
        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert_eq!(row.p_value, row.score_p_value.expect("score p"));
        assert!(row.spa_p_value.is_none());
        assert!(row.error_kind.is_none());
    }

    /// SPA success replaces headline beta with `sgn(U) * sqrt(chi_square) * SE`
    /// and leaves score beta, score odds ratio, and the score SE untouched.
    fn assert_spa_headline_row(row: &AssociationResult) {
        assert_eq!(
            row.regression_type,
            RegressionType::SPA,
            "fixture must produce an SPA-success row, not {:?}",
            row.error_kind
        );
        assert!(row.spa_p_value.is_some());
        let beta = row.beta.expect("SPA success writes headline beta");
        let chi_square = row.chi_square.expect("SPA success writes chi_square");
        let se = row.standard_error.expect("score SE stays on the row");
        assert!(
            crate::headline_effect::spa_beta_magnitude_matches_chi_square(beta, chi_square, se),
            "beta={beta} chi_square={chi_square} se={se}"
        );

        let score_u = row.score_statistic.expect("score U is not rewritten");
        let information = row.score_variance.expect("score V is not rewritten");
        let score_beta = (score_u / information) as f32;
        let expected =
            crate::headline_effect::spa_headline_beta(score_u, chi_square, f64::from(se));
        assert_eq!(row.beta, Some(expected));
        let separation = (f64::from(beta) - f64::from(score_beta)).abs();
        assert!(
            separation > 1e-4,
            "fixture must separate SPA beta from score beta (delta {separation})"
        );
        assert_eq!(row.score_beta, Some(score_beta));
        assert_eq!(
            row.score_odds_ratio,
            Some((score_u / information).exp() as f32)
        );
        assert_eq!(row.standard_error, Some((1.0 / information.sqrt()) as f32));
        assert_odds_ratio_is_exp_beta(row);
        assert_ne!(row.odds_ratio(), row.score_odds_ratio);
    }

    fn assert_odds_ratio_is_exp_beta(row: &AssociationResult) {
        let expected = f64::from(row.beta.expect("headline beta")).exp();
        let odds_ratio = f64::from(row.odds_ratio().expect("odds ratio"));
        assert!(
            (odds_ratio - expected).abs() <= 1e-6 * expected,
            "odds_ratio {odds_ratio} vs exp(beta) {expected}"
        );
    }

    /// Mirror of [`build_variant`]: everyone is ALT except the same eight
    /// carriers. Score and SPA fit stored ALT, so the written beta is the
    /// negation of the rare-ALT twin and the row is not reoriented.
    fn build_alt_major_variant(n_samples: u32) -> ETXRoaringGenotype {
        let mut variant = ETXRoaringGenotype::new("chr1:4200:A:G".to_string());
        let carriers = [0u32, 1, 2, 10, 11, 12, 30, 31];
        for idx in 0..n_samples {
            if carriers.contains(&idx) {
                variant.hets.add(idx);
            } else {
                variant.encoded_homs.add(idx);
            }
        }
        variant
    }

    #[test]
    fn spa_alt_major_keeps_stored_alt_and_matches_rare_twin_p() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_flip", n_samples);
        let mut processor = build_processor(n_samples, true, false, 0.05);
        processor.disable_correction_bounds_for_test();
        let rare = run_single(&processor, &phenotype, build_variant(), n_samples);
        let major = run_single(
            &processor,
            &phenotype,
            build_alt_major_variant(n_samples),
            n_samples,
        );

        assert_eq!(rare.regression_type, RegressionType::SPA);
        // Residualized SPA crosses the z gate on both codings. The written
        // effect stays per stored ALT: the alt-major beta is the negation,
        // and the row is not reoriented.
        assert_eq!(major.regression_type, RegressionType::SPA);
        assert!(!major.reoriented, "score and SPA fit stored ALT");
        assert!(!rare.reoriented);
        assert_eq!(major.score_beta, rare.score_beta.map(|beta| -beta));
        let rare_beta = rare.beta.expect("rare SPA beta");
        let major_beta = major.beta.expect("alt-major SPA beta");
        // Each coding fits its own saddlepoint, so the headline betas are
        // negations up to that approximation. The score beta above is exact.
        assert!(
            (f64::from(major_beta) + f64::from(rare_beta)).abs() <= 1e-3,
            "alt-major SPA beta {major_beta} is the negation of rare ALT {rare_beta}"
        );
        let rare_p = rare.p_value;
        let major_p = major.p_value;
        assert!(
            (rare_p - major_p).abs() <= 1e-3 * rare_p.max(1.0),
            "SPA p-value stays in the same tail: rare {rare_p} major {major_p}"
        );
        assert_eq!(major.table.n_alt_alleles, rare.table.n_ref_alleles);
        assert_eq!(major.table.n_ref_alleles, rare.table.n_alt_alleles);
    }

    #[test]
    fn spa_headline_below_z_gate_stays_score_test() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_gate", n_samples);
        let variant = build_variant();
        let processor = build_processor_with_z_threshold(n_samples, true, false, 0.05, 1e9);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert!(row.spa_p_value.is_none());
        assert_eq!(row.beta, row.score_beta);
        let score_u = row.score_statistic.expect("score U");
        let information = row.score_variance.expect("score V");
        assert_eq!(row.score_beta, Some((score_u / information) as f32));
        assert_eq!(row.odds_ratio(), row.score_odds_ratio);
    }

    #[test]
    fn spa_with_firth_enabled_uses_terminal_firth_when_threshold_forces_fallback() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_firth", n_samples);
        let variant = build_variant();
        let mut processor = build_processor(n_samples, true, true, 1.0);
        processor.disable_correction_bounds_for_test();

        let row = run_single(&processor, &phenotype, variant, n_samples);

        assert_eq!(row.regression_type, RegressionType::FirthRegression);
        assert!(row.firth_p_value.is_some());
        assert!(row.p_value.is_finite());
        assert!(row.score_p_value.is_some_and(|p| p.is_finite()));
        assert!(
            row.spa_p_value.is_some() || row.error_kind == Some(GwasErrorKind::SpaCorrectionFailed)
        );
        if row.spa_p_value.is_some() {
            assert_eq!(row.beta, row.firth_beta);
            assert_ne!(
                row.beta, row.score_beta,
                "Firth headline must replace the SPA beta on this fixture"
            );
        }
        assert!(row.firth_odds_ratio.is_some());
        assert_eq!(row.odds_ratio(), row.firth_odds_ratio);
    }

    /// Both solvers are constructed, SPA fails, and the next Firth fit is
    /// forced to non-convergence. The score path's `firth_failure_result`
    /// overwrites `SpaCorrectionFailed` and does not change the type, so the
    /// terminal test stays `ScoreTest`. This fixture's companion Fisher mode
    /// is off, so finalize has nothing to promote and the headline stays
    /// non-finite. The kind remaining `FirthNonConvergence` is what keeps the
    /// SPA withhold predicate from matching. A second finalize does not
    /// restore `SpaCorrectionFailed`.
    #[test]
    fn firth_non_convergence_wins_over_spa_correction_failed_when_both_fail() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_firth_fail", n_samples);
        let variant = build_variant();
        let mut processor = build_processor(n_samples, true, true, 1.0);
        processor.disable_correction_bounds_for_test();
        FORCED_SPA_FAILURE
            .with(|slot| slot.set(Some(crate::spa::SpaFailure::RootFindingNonConvergence)));
        FORCED_FIRTH_FAILURE.with(|slot| slot.set(true));

        let mut row = run_single(&processor, &phenotype, variant, n_samples);

        assert_eq!(row.error_kind, Some(GwasErrorKind::FirthNonConvergence));
        assert_ne!(row.error_kind, Some(GwasErrorKind::SpaCorrectionFailed));
        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert!(!row.p_value.is_finite());
        assert!(row.fe_p_value.is_none(), "companion Fisher mode is off");
        assert!(row.chi_square.is_none());
        assert!(!row.keeps_terminal_stats_without_headline());
        row.finalize_with_fisher_fallback(FisherHeadline::default());
        assert_eq!(row.error_kind, Some(GwasErrorKind::FirthNonConvergence));
        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert!(!row.p_value.is_finite());
    }

    /// Both solvers constructed and SPA failed: the row falls through to the
    /// Firth gate instead of withholding the score headline. Gate closed
    /// keeps the score test as the headline; gate open refits with Firth.
    /// No `--binary-correction` value constructs both solvers.
    #[test]
    fn spa_firth_failed_spa_row_follows_the_firth_gate() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_firth_gate", n_samples);
        for (threshold, expected) in [
            (f64::MIN_POSITIVE, RegressionType::ScoreTest),
            (1.0, RegressionType::FirthRegression),
        ] {
            let mut processor = build_processor(n_samples, true, true, threshold);
            processor.disable_correction_bounds_for_test();
            FORCED_SPA_FAILURE
                .with(|slot| slot.set(Some(crate::spa::SpaFailure::RootFindingNonConvergence)));

            let row = run_single(&processor, &phenotype, build_variant(), n_samples);

            assert_eq!(row.regression_type, expected, "threshold {threshold}");
            assert!(row.p_value.is_finite(), "threshold {threshold}");
            assert_eq!(row.error_kind, Some(GwasErrorKind::SpaCorrectionFailed));
            let headline = match expected {
                RegressionType::FirthRegression => row.firth_p_value,
                _ => row.score_p_value,
            };
            assert_eq!(Some(row.p_value), headline, "threshold {threshold}");
        }
    }

    /// `firth_pvalue_threshold` keeps 0.05 while Firth is off. That value
    /// must not trigger Firth or the Firth Fisher skip.
    #[test]
    fn disarmed_firth_with_leftover_threshold_keeps_the_score_test() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_no_firth", n_samples);
        let variant = build_variant();
        let mut processor = build_processor(n_samples, false, false, 0.05);
        processor.disable_correction_bounds_for_test();

        let row = run_single(&processor, &phenotype, variant, n_samples);

        assert!(!processor.config.enable_firth_fallback);
        assert_eq!(processor.config.firth_pvalue_threshold, 0.05);
        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert!(row.score_p_value.is_some());
        assert!(row.firth_p_value.is_none());
        assert_ne!(row.regression_type, RegressionType::FisherExact);
        assert_ne!(row.regression_type, RegressionType::FirthRegression);
    }

    /// Processor-level invalid state: SPA and Firth are both constructed with a
    /// Firth threshold of 0, which the CLI and engine boundaries reject. Firth
    /// must not enter, and the failed SPA headline must not be withheld. The withhold
    /// runs only when Firth fallback is off. A positive comparison against 0
    /// is false for a finite score p, so the score headline stays.
    #[test]
    fn both_solvers_with_firth_threshold_zero_keeps_the_failed_spa_headline() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype("phe_spa_firth_zero", n_samples);
        let variant = build_variant();
        let mut processor = build_processor(n_samples, true, true, 0.0);
        processor.disable_correction_bounds_for_test();
        FORCED_SPA_FAILURE
            .with(|slot| slot.set(Some(crate::spa::SpaFailure::RootFindingNonConvergence)));

        let row = run_single(&processor, &phenotype, variant, n_samples);

        assert_eq!(row.error_kind, Some(GwasErrorKind::SpaCorrectionFailed));
        assert_ne!(row.regression_type, RegressionType::FirthRegression);
        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        let score_p = row.score_p_value.expect("score p");
        assert!(score_p.is_finite());
        assert_eq!(row.p_value, score_p);
        assert!(
            row.p_value.is_finite(),
            "failed SPA headline stays the score p"
        );
        assert!(!row.keeps_terminal_stats_without_headline());
        assert_eq!(row.result_status, ResultStatus::OkWithCaveat);
    }

    /// ALT is the major allele: 39 alternate homozygotes and one REF
    /// homozygote. The REF count is 2, below the live MAC ceiling, and the
    /// expected cell is below 1. The z gate is open. Fisher replaces SPA.
    /// The rare-ALT twin (one alternate homozygote, 39 REF homozygotes) is
    /// the same decision.
    #[test]
    fn alt_major_variant_below_mac_ceiling_emits_fisher_for_spa() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_spa_alt_major", 10);
        let mut alt_major = ETXRoaringGenotype::new("chr1:4222:A:G".to_string());
        for idx in 0..n_samples {
            if idx != 20 {
                alt_major.encoded_homs.add(idx);
            }
        }
        let mut rare_alt = ETXRoaringGenotype::new("chr1:4223:A:G".to_string());
        rare_alt.encoded_homs.add(20);

        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let major = run_single(&processor, &phenotype, alt_major, n_samples);
        let rare = run_single(&processor, &phenotype, rare_alt, n_samples);

        assert_eq!(major.table.n_alt_alleles, 78);
        assert_eq!(major.table.minor_allele_count(), 2);
        assert_eq!(rare.table.n_alt_alleles, 2);
        assert_eq!(rare.table.minor_allele_count(), 2);
        for row in [&major, &rare] {
            let expected =
                expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
            assert!((expected - 0.5).abs() < 1e-12, "EMCC {expected}");
            assert_eq!(row.regression_type, RegressionType::FisherExact);
            assert_eq!(
                row.error_kind,
                Some(GwasErrorKind::RegressionSkippedLowSampleBound)
            );
            assert_skip_detail_mac(row, "spa skipped: effective MAC 2");
        }
    }

    /// Sample 21 is genotype-missing. Sample 20 is the REF homozygote that
    /// supplies the two minor alleles, so effective MAC is 2. A missing call
    /// is not an allele. The skip detail prints that table count.
    #[test]
    fn genotype_missing_sample_is_excluded_from_effective_mac() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_spa_missing_mac", 10);
        let mut variant = ETXRoaringGenotype::new("chr1:4228:A:G".to_string());
        for idx in 0..n_samples {
            if idx == 21 {
                variant.missings.add(idx);
            } else if idx != 20 {
                variant.encoded_homs.add(idx);
            }
        }
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.n_gt_missing, 1);
        assert_eq!(row.table.minor_allele_count(), 2);
        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_skip_detail_mac(&row, "spa skipped: effective MAC 2");
    }

    /// Rare-ALT twin of the missing row: one alternate homozygote and one
    /// genotype-missing sample, everyone else a REF homozygote. The missing
    /// call is excluded from the table, so the minor allele count is the two
    /// ALT alleles. The skip detail prints that table MAC.
    #[test]
    fn rare_alt_genotype_missing_sample_is_excluded_from_effective_mac_for_spa() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_spa_rare_missing_mac", 10);
        let variant = rare_alt_hom_with_missing("chr1:4239:A:G");
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.n_gt_missing, 1);
        assert_eq!(row.table.n_alt_alleles, 2);
        assert_eq!(row.table.minor_allele_count(), 2);
        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_skip_detail_mac(&row, "spa skipped: effective MAC 2");
    }

    /// Two heterozygotes on an alternate-homozygote background. Each het
    /// contributes one REF allele, so the minor allele is REF and the count
    /// is 2. The rare-ALT twin is two heterozygotes and no alternate
    /// homozygote: the minor allele is ALT and the count is also 2. Both
    /// breach the live ceilings. A het counted as 0 or 2 on the REF side
    /// would print a different MAC.
    #[test]
    fn alt_major_heterozygote_counts_one_ref_allele_and_emits_fisher() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_spa_alt_major_het", 10);
        let mut alt_major = ETXRoaringGenotype::new("chr1:4229:A:G".to_string());
        for idx in 0..n_samples {
            if idx == 20 || idx == 21 {
                alt_major.hets.add(idx);
            } else {
                alt_major.encoded_homs.add(idx);
            }
        }
        let mut rare_alt = ETXRoaringGenotype::new("chr1:4230:A:G".to_string());
        rare_alt.hets.add(20);
        rare_alt.hets.add(21);

        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let major = run_single(&processor, &phenotype, alt_major, n_samples);
        let rare = run_single(&processor, &phenotype, rare_alt, n_samples);

        assert_eq!(major.table.n_alt_alleles, 78);
        assert_eq!(major.table.n_ref_alleles, 2);
        assert_eq!(major.table.minor_allele_count(), 2);
        assert_eq!(rare.table.n_alt_alleles, 2);
        assert_eq!(rare.table.minor_allele_count(), 2);
        for row in [&major, &rare] {
            let expected =
                expected_min_cell_count(row.table.n, row.table.n_cases, row.table.n_alt_alleles);
            assert!((expected - 0.5).abs() < 1e-12, "EMCC {expected}");
            assert_eq!(row.regression_type, RegressionType::FisherExact);
            assert_eq!(
                row.error_kind,
                Some(GwasErrorKind::RegressionSkippedLowSampleBound)
            );
            assert_skip_detail_mac(row, "spa skipped: effective MAC 2");
        }
    }

    /// Same two REF-side heterozygotes with the ceiling equal to that count.
    /// Equality attempts SPA. The rare-ALT twin (two heterozygotes, minor
    /// allele ALT) also attempts SPA. A failure outcome is acceptable because
    /// the table may not converge.
    #[test]
    fn alt_major_heterozygote_count_over_the_mac_ceiling_attempts_spa() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_spa_alt_major_het_eq", 10);
        let mut alt_major = ETXRoaringGenotype::new("chr1:4231:A:G".to_string());
        for idx in 0..n_samples {
            if idx == 20 || idx == 21 {
                alt_major.hets.add(idx);
            } else {
                alt_major.encoded_homs.add(idx);
            }
        }
        let mut rare_alt = ETXRoaringGenotype::new("chr1:4232:A:G".to_string());
        rare_alt.hets.add(20);
        rare_alt.hets.add(21);

        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_mac_for_test(1);
        let major = run_single(&processor, &phenotype, alt_major, n_samples);
        let rare = run_single(&processor, &phenotype, rare_alt, n_samples);
        for row in [&major, &rare] {
            assert_eq!(row.table.minor_allele_count(), 2);
            assert_solver_attempted_over_ceiling(row, 1);
        }
    }

    /// Same ALT-major table with a MAC ceiling of 1, below the REF count 2.
    /// Exceeding it attempts SPA. A failure outcome is acceptable because the
    /// table may not converge.
    #[test]
    fn alt_major_count_over_the_mac_ceiling_attempts_spa() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_spa_alt_major_eq", 10);
        let mut variant = ETXRoaringGenotype::new("chr1:4224:A:G".to_string());
        for idx in 0..n_samples {
            if idx != 20 {
                variant.encoded_homs.add(idx);
            }
        }
        let mut processor = build_processor_with_z_threshold(n_samples, true, false, 0.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_mac_for_test(1);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.minor_allele_count(), 2);
        assert_solver_attempted_over_ceiling(&row, 1);
    }

    /// ALT-major missing row and its rare-ALT twin. Sample 21 is
    /// genotype-missing. On the ALT-major row the remaining REF homozygote is
    /// MAC 2; on the rare-ALT row the one alternate homozygote is MAC 2. Both
    /// print that table MAC and emit Fisher.
    #[test]
    fn firth_genotype_missing_rows_print_table_effective_mac() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_firth_missing_mac", 10);
        let alt_major = alt_major_hom_with_missing(n_samples, "chr1:4240:A:G");
        let rare_alt = rare_alt_hom_with_missing("chr1:4241:A:G");
        let mut processor = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let major = run_single(&processor, &phenotype, alt_major, n_samples);
        let rare = run_single(&processor, &phenotype, rare_alt, n_samples);
        for row in [&major, &rare] {
            assert_eq!(row.table.n_gt_missing, 1);
            assert_eq!(row.table.minor_allele_count(), 2);
            assert_eq!(row.regression_type, RegressionType::FisherExact);
            assert_eq!(
                row.error_kind,
                Some(GwasErrorKind::RegressionSkippedLowSampleBound)
            );
            assert_skip_detail_mac(row, "firth skipped: effective MAC 2");
        }
    }

    /// ALT-major twin of the one-homozygote row: 39 alternate homozygotes and
    /// one REF homozygote. REF count 2 is below the live MAC ceiling and the
    /// expected cell is below 1, so Firth is not attempted. The rare-ALT twin
    /// takes the same path.
    #[test]
    fn firth_alt_major_variant_below_mac_ceiling_emits_fisher() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_firth_alt_major", 10);
        let mut alt_major = ETXRoaringGenotype::new("chr1:4225:A:G".to_string());
        for idx in 0..n_samples {
            if idx != 20 {
                alt_major.encoded_homs.add(idx);
            }
        }
        let mut rare_alt = ETXRoaringGenotype::new("chr1:4226:A:G".to_string());
        rare_alt.encoded_homs.add(20);

        let mut processor = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let major = run_single(&processor, &phenotype, alt_major, n_samples);
        let rare = run_single(&processor, &phenotype, rare_alt, n_samples);

        assert_eq!(major.table.minor_allele_count(), 2);
        assert_eq!(rare.table.minor_allele_count(), 2);
        for row in [&major, &rare] {
            assert_eq!(row.regression_type, RegressionType::FisherExact);
            assert_eq!(
                row.error_kind,
                Some(GwasErrorKind::RegressionSkippedLowSampleBound)
            );
            assert_skip_detail_mac(row, "firth skipped: effective MAC 2");
        }
    }

    /// Two heterozygotes on an alternate-homozygote background. Each het is
    /// one REF allele, so MAC is 2 and the minor allele is REF. The rare-ALT
    /// twin is two heterozygotes: the minor allele is ALT and MAC is 2.
    /// Both emit Fisher. The same tables with the ceiling equal to 2 attempt
    /// Firth, including a processor with no covariate matrix.
    #[test]
    fn firth_alt_major_heterozygote_counts_one_ref_allele_and_emits_fisher() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_firth_alt_major_het", 10);
        let alt_major = alt_major_two_hets(n_samples, "chr1:4233:A:G");
        let rare_alt = rare_alt_two_hets("chr1:4234:A:G");

        let mut processor = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        let major = run_single(&processor, &phenotype, alt_major, n_samples);
        let rare = run_single(&processor, &phenotype, rare_alt, n_samples);

        assert_eq!(major.table.n_alt_alleles, 78);
        assert_eq!(major.table.n_ref_alleles, 2);
        assert_eq!(major.table.minor_allele_count(), 2);
        assert_eq!(rare.table.n_alt_alleles, 2);
        assert_eq!(rare.table.minor_allele_count(), 2);
        for row in [&major, &rare] {
            assert_eq!(row.regression_type, RegressionType::FisherExact);
            assert_eq!(
                row.error_kind,
                Some(GwasErrorKind::RegressionSkippedLowSampleBound)
            );
            assert_skip_detail_mac(row, "firth skipped: effective MAC 2");
        }

        let mut no_covariates = build_processor_without_covariates(n_samples, false, true);
        no_covariates.set_min_cell_count_threshold_for_test(0);
        let intercept_major = run_single(
            &no_covariates,
            &phenotype,
            alt_major_two_hets(n_samples, "chr1:4235:A:G"),
            n_samples,
        );
        let intercept_rare = run_single(
            &no_covariates,
            &phenotype,
            rare_alt_two_hets("chr1:4236:A:G"),
            n_samples,
        );
        for row in [&intercept_major, &intercept_rare] {
            assert_eq!(row.table.minor_allele_count(), 2);
            assert_eq!(row.regression_type, RegressionType::FisherExact);
            assert_skip_detail_mac(row, "firth skipped: effective MAC 2");
        }

        let mut over_ceiling = build_processor_without_covariates(n_samples, false, true);
        over_ceiling.set_min_cell_count_threshold_for_test(0);
        over_ceiling.set_fet_max_mac_for_test(1);
        let ceiling_major = run_single(
            &over_ceiling,
            &phenotype,
            alt_major_two_hets(n_samples, "chr1:4237:A:G"),
            n_samples,
        );
        let ceiling_rare = run_single(
            &over_ceiling,
            &phenotype,
            rare_alt_two_hets("chr1:4238:A:G"),
            n_samples,
        );
        for row in [&ceiling_major, &ceiling_rare] {
            assert_eq!(row.table.minor_allele_count(), 2);
            assert_solver_attempted_over_ceiling(row, 1);
        }
    }

    fn assert_skip_detail_mac(row: &AssociationResult, prefix: &str) {
        let mac = row.table.minor_allele_count();
        let details = row.error_details.as_deref().expect("skip details");
        let needle = format!("{prefix} <= --fet-max-mac 100");
        assert!(details.contains(&needle), "{details}");
        let printed = format!("effective MAC {mac}");
        assert!(
            details.contains(&printed),
            "printed MAC must equal table minor_allele_count {mac}: {details}"
        );
    }

    /// Equality is not a skip. A detail that names this ceiling, or that
    /// prints a MAC other than the table count, fails the attempt.
    fn assert_solver_attempted_over_ceiling(row: &AssociationResult, ceiling: u32) {
        assert_ne!(
            row.error_kind,
            Some(GwasErrorKind::RegressionSkippedLowSampleBound),
            "MAC {} is over ceiling {ceiling}: {:?}",
            row.table.minor_allele_count(),
            row.error_details
        );
        let details = row.error_details.as_deref().unwrap_or("");
        assert!(
            !details.contains("effective MAC"),
            "a row over the ceiling must not print an effective-MAC skip against ceiling {ceiling}: {details}"
        );
    }

    fn alt_major_hom_with_missing(n_samples: u32, variant_id: &str) -> ETXRoaringGenotype {
        let mut variant = ETXRoaringGenotype::new(variant_id.to_string());
        for idx in 0..n_samples {
            if idx == 21 {
                variant.missings.add(idx);
            } else if idx != 20 {
                variant.encoded_homs.add(idx);
            }
        }
        variant
    }

    fn rare_alt_hom_with_missing(variant_id: &str) -> ETXRoaringGenotype {
        let mut variant = ETXRoaringGenotype::new(variant_id.to_string());
        variant.encoded_homs.add(20);
        variant.missings.add(21);
        variant
    }

    fn alt_major_two_hets(n_samples: u32, variant_id: &str) -> ETXRoaringGenotype {
        let mut variant = ETXRoaringGenotype::new(variant_id.to_string());
        for idx in 0..n_samples {
            if idx == 20 || idx == 21 {
                variant.hets.add(idx);
            } else {
                variant.encoded_homs.add(idx);
            }
        }
        variant
    }

    fn rare_alt_two_hets(variant_id: &str) -> ETXRoaringGenotype {
        let mut variant = ETXRoaringGenotype::new(variant_id.to_string());
        variant.hets.add(20);
        variant.hets.add(21);
        variant
    }

    fn build_processor_without_covariates(
        n_samples: u32,
        spa_enabled: bool,
        enable_firth_fallback: bool,
    ) -> VectorizedBatchProcessor {
        let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("s{i}")).collect();
        let mut config = VectorizedBatchConfig {
            spa_enabled,
            enable_firth_fallback,
            firth_pvalue_threshold: 1.0,
            ..VectorizedBatchConfig::default()
        };
        config.set_min_cell_count_threshold(1);
        VectorizedBatchProcessorBuilder::new(
            sample_ids,
            config,
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor init")
    }

    /// Same ALT-major table with a MAC ceiling of 1, below the REF count 2.
    /// Exceeding it attempts Firth. A failure outcome is acceptable because the
    /// table may not converge.
    #[test]
    fn firth_alt_major_count_over_the_mac_ceiling_attempts_firth() {
        let n_samples = 40u32;
        let phenotype = build_case_control_phenotype_with_cases("phe_firth_alt_major_eq", 10);
        let mut variant = ETXRoaringGenotype::new("chr1:4227:A:G".to_string());
        for idx in 0..n_samples {
            if idx != 20 {
                variant.encoded_homs.add(idx);
            }
        }
        let mut processor = build_processor_with_z_threshold(n_samples, false, true, 1.0, 0.0);
        processor.set_min_cell_count_threshold_for_test(0);
        processor.set_fet_max_mac_for_test(1);
        let row = run_single(&processor, &phenotype, variant, n_samples);
        assert_eq!(row.table.minor_allele_count(), 2);
        assert_solver_attempted_over_ceiling(&row, 1);
    }
}
