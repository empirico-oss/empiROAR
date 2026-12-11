use super::*;
use crate::logistic_null_model_fit::NullFitError;

/// Why no null model was cached for one `(phenotype, sample set, chromosome)`.
#[derive(Debug)]
pub(super) enum NullModelError {
    /// The standard fit left no model a score test can use: the response it
    /// saw was constant, every weight collapsed, or it kept almost no
    /// information. The work is never score-tested; under
    /// `--always-fisher-exact` it gets Fisher-only rows.
    Unusable(NullFitError),
    Failed(String),
}

impl NullModelError {
    pub(super) fn leaves_no_usable_model(&self) -> bool {
        matches!(self, NullModelError::Unusable(_))
    }
}

/// The disposition of every standard-fit failure. Exhaustive so a new
/// [`NullFitError`] variant is classified here before it compiles.
impl From<NullFitError> for NullModelError {
    fn from(error: NullFitError) -> Self {
        match error {
            NullFitError::ConstantResponse(_)
            | NullFitError::PerfectSeparation(_)
            | NullFitError::Degenerate(_) => NullModelError::Unusable(error),
            NullFitError::InversionError(_)
            | NullFitError::NonConvergence(_)
            | NullFitError::DimensionError(_) => {
                NullModelError::Failed(format!("Failed to fit standard null model: {error}"))
            }
        }
    }
}

impl std::fmt::Display for NullModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NullModelError::Unusable(error) => write!(f, "{error}"),
            NullModelError::Failed(detail) => f.write_str(detail),
        }
    }
}

pub(super) fn get_precomputed_null_model(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    chromosome: &str,
    sample_set_id: &str,
    use_firth_penalty: bool,
) -> Result<Arc<NullModel>, String> {
    let model_type = if use_firth_penalty {
        "firth"
    } else {
        "standard"
    };
    let cache_key =
        VectorizedBatchProcessor::null_model_cache_key(model_type, &phenotype.id, sample_set_id);

    processor
        .null_fits(chromosome)
        .and_then(|fits| {
            fits.models
                .get(&cache_key)
                .map(|entry| Arc::clone(entry.value()))
        })
        .ok_or_else(|| null_model_not_precomputed(&phenotype.id, sample_set_id, chromosome))
}

pub(super) fn null_model_not_precomputed(
    phenotype_id: &str,
    sample_set_id: &str,
    chromosome: &str,
) -> String {
    format!(
        "Null model not precomputed for phenotype '{phenotype_id}' ancestry '{sample_set_id}' chr '{chromosome}'"
    )
}

/// The pair's Firth null state on `projection_samples`, gathered from its
/// precomputed Firth null fit on `chromosome`.
pub(super) fn gather_firth_null(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    chromosome: &str,
    sample_set_id: &str,
    projection_samples: &[usize],
) -> Result<super::firth_path::FirthNull, super::firth_path::FirthNullError> {
    use super::firth_path::{FirthNull, FirthNullError};
    #[cfg(test)]
    processor
        .firth_gathers
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let model = get_precomputed_null_model(processor, phenotype, chromosome, sample_set_id, true)
        .map_err(|_| FirthNullError::NotPrecomputed)?;
    let NullModel::Firth(fit) = &*model else {
        return Err(FirthNullError::NotFirth);
    };
    FirthNull::at_samples(fit, projection_samples).map_err(|detail| {
        warn!(
            "No Firth null state for phenotype {} ancestry {} chr {}: {detail}",
            phenotype.id, sample_set_id, chromosome
        );
        FirthNullError::Unprepared(super::firth_path::firth_row_error(
            processor,
            GwasErrorKind::FirthOffsetPreparation,
            detail,
        ))
    })
}

#[cfg(test)]
static NULL_MODEL_FIT_CALLS: std::sync::Mutex<Vec<(String, String)>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(test)]
static NULL_MODEL_FIT_CHROMOSOMES: std::sync::Mutex<Vec<(String, String, String)>> =
    std::sync::Mutex::new(Vec::new());

/// Calls recorded since the last [`take_null_model_fit_calls`].
///
/// Process-wide, not thread-local: the warm-up and ancestry precompute fit
/// inside `par_iter`, and a thread-local spy would miss those calls.
#[cfg(test)]
pub(crate) fn take_null_model_fit_calls() -> Vec<(String, String)> {
    std::mem::take(
        &mut *NULL_MODEL_FIT_CALLS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
    )
}

/// `(phenotype, sample set, chromosome)` recorded since process start, for
/// `phenotype_id` only. Other phenotypes stay in the spy.
///
/// The spy is process-wide. Filtering under the lock keeps a concurrent test
/// that drains the whole vec from deleting this phenotype's rows first, and
/// keeps this call from deleting theirs.
#[cfg(test)]
pub(crate) fn take_null_model_fit_chromosomes_for(
    phenotype_id: &str,
) -> Vec<(String, String, String)> {
    let mut calls = NULL_MODEL_FIT_CHROMOSOMES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (matched, rest) = calls.drain(..).partition(|call| call.0 == phenotype_id);
    *calls = rest;
    matched
}

/// One stored null fit seen by the test spy. The model is held weakly.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct NullFitBuild {
    pub(crate) chromosome: String,
    pub(crate) model: std::sync::Weak<NullModel>,
}

#[cfg(test)]
static NULL_FIT_BUILDS: std::sync::LazyLock<dashmap::DashMap<String, Vec<NullFitBuild>>> =
    std::sync::LazyLock::new(dashmap::DashMap::new);

/// Record the stored fits of `phenotype_id` until [`take_null_fit_builds`].
/// Unregistered phenotypes are not recorded, so each test uses its own ids.
#[cfg(test)]
pub(crate) fn spy_null_fit_builds(phenotype_id: &str) {
    NULL_FIT_BUILDS.insert(phenotype_id.to_string(), Vec::new());
}

#[cfg(test)]
pub(crate) fn null_fit_builds(phenotype_id: &str) -> Vec<NullFitBuild> {
    NULL_FIT_BUILDS
        .get(phenotype_id)
        .map(|builds| builds.clone())
        .unwrap_or_default()
}

#[cfg(test)]
pub(crate) fn take_null_fit_builds(phenotype_id: &str) -> Vec<NullFitBuild> {
    NULL_FIT_BUILDS
        .remove(phenotype_id)
        .map(|(_, builds)| builds)
        .unwrap_or_default()
}

pub(super) fn compute_and_cache_null_model(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    chromosome: &str,
    sample_set_id: &str,
    ancestry_filter: Option<&Bitmap>,
    use_firth_penalty: bool,
    design: Option<&crate::covariate_preflight::EffectiveCovariateDesign>,
) -> Result<Arc<NullModel>, NullModelError> {
    #[cfg(test)]
    {
        NULL_MODEL_FIT_CALLS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push((phenotype.id.clone(), sample_set_id.to_string()));
        NULL_MODEL_FIT_CHROMOSOMES
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push((
                phenotype.id.clone(),
                sample_set_id.to_string(),
                chromosome.to_string(),
            ));
    }
    let model_type = if use_firth_penalty {
        "firth"
    } else {
        "standard"
    };
    let fits = processor.null_fits(chromosome).ok_or_else(|| {
        NullModelError::Failed(format!(
            "internal error: no chromosome scope is open for LOCO null fits on '{chromosome}'"
        ))
    })?;
    let cache_key =
        VectorizedBatchProcessor::null_model_cache_key(model_type, &phenotype.id, sample_set_id);

    let null_fit = compute_null_model_on_demand(
        processor,
        phenotype,
        chromosome,
        sample_set_id,
        ancestry_filter,
        use_firth_penalty,
        design,
    );

    match null_fit {
        Ok(null_fit) => {
            let arc = Arc::new(null_fit);
            fits.models.insert(cache_key, Arc::clone(&arc));
            #[cfg(test)]
            if let Some(mut builds) = NULL_FIT_BUILDS.get_mut(&phenotype.id) {
                builds.push(NullFitBuild {
                    chromosome: chromosome.to_string(),
                    model: Arc::downgrade(&arc),
                });
            }
            if use_firth_penalty {
                processor.clear_firth_precompute_failure(&phenotype.id, sample_set_id, chromosome);
            }
            Ok(arc)
        }
        Err(e) => {
            if use_firth_penalty {
                processor.record_firth_precompute_failure(
                    &phenotype.id,
                    sample_set_id,
                    chromosome,
                    &e.to_string(),
                );
            }
            Err(e)
        }
    }
}

pub(super) fn compute_null_model_on_demand(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    chromosome: &str,
    sample_set_id: &str,
    ancestry_filter: Option<&Bitmap>,
    use_firth_penalty: bool,
    design: Option<&crate::covariate_preflight::EffectiveCovariateDesign>,
) -> Result<NullModel, NullModelError> {
    let (final_indices, loco_offset) = get_valid_samples_for_null_model(
        processor,
        phenotype,
        chromosome,
        sample_set_id,
        ancestry_filter,
    )
    .map_err(NullModelError::Failed)?;

    if final_indices.len() < 10 {
        return Err(NullModelError::Failed(format!(
            "Insufficient valid samples for phenotype {} ancestry {}",
            phenotype.id, sample_set_id
        )));
    }

    let covariates_full = processor
        .covariate_matrix()
        .cloned()
        .unwrap_or_else(|| Array2::ones((processor.master_sample_ids().len(), 1)));

    let phenotypes_single = vec![phenotype.clone()];
    let dummy_variants = vec![];
    let cache_optimized_block = ContiguousBlock::from_variants_batch(
        &dummy_variants,
        &phenotypes_single,
        &covariates_full,
        &final_indices,
    )
    .map_err(|e| NullModelError::Failed(format!("Failed to create null model block: {}", e)))?;

    let cov_full = cache_optimized_block.covariates;
    let phenotype_array = cache_optimized_block.phenotypes.column(0).to_owned();

    // Covariate preflight (flag-gated): when a reduced design was decided for this
    // pair, fit on only its kept columns so `inv_xt_w_x` is k×k. `None` keeps the
    // full design — the byte-identical path for flag-off and healthy pairs.
    let (cov_sub, kept_columns) = match design {
        Some(d) => (
            cov_full.select(ndarray::Axis(1), &d.kept_columns),
            Some(d.kept_columns.clone()),
        ),
        None => (cov_full, None),
    };

    if use_firth_penalty {
        // Firth shares the unified standard-derived design (same kept columns);
        // its offset is sample-indexed so it stores no kept_columns of its own.
        fit_firth_null_model(
            processor,
            &phenotype_array,
            &cov_sub,
            loco_offset.as_ref(),
            &final_indices,
        )
        .map_err(NullModelError::Failed)
    } else {
        fit_standard_null_model(
            &phenotype_array,
            &cov_sub,
            loco_offset.as_ref(),
            &final_indices,
            kept_columns,
        )
    }
}

/// Build the `(X, y, offset)` a covariate-preflight check needs for one
/// `(sample_set, phenotype, chromosome)` pair — the *same* design the standard
/// null precompute fits, by reusing [`get_valid_samples_for_null_model`] and
/// [`ContiguousBlock`]. Returns `None` when sample resolution or block
/// construction fails, so the caller falls back to the normal fit path (which
/// surfaces the real error) rather than masking it as a preflight outcome.
fn build_preflight_inputs(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    chromosome: &str,
    sample_set_id: &str,
    ancestry_filter: Option<&Bitmap>,
) -> Option<(Array2<f64>, Array1<f64>, Option<Array1<f64>>)> {
    let (final_indices, loco_offset) = match get_valid_samples_for_null_model(
        processor,
        phenotype,
        chromosome,
        sample_set_id,
        ancestry_filter,
    ) {
        Ok(v) => v,
        Err(e) => {
            debug!(
                "covariate preflight: sample resolution failed for '{}' ancestry '{}' chr '{}' ({e}); not acting",
                phenotype.id, sample_set_id, chromosome
            );
            return None;
        }
    };

    let covariates_full = processor
        .covariate_matrix()
        .cloned()
        .unwrap_or_else(|| Array2::ones((processor.master_sample_ids().len(), 1)));
    let phenotypes_single = vec![phenotype.clone()];
    let dummy_variants = vec![];
    let block = match ContiguousBlock::from_variants_batch(
        &dummy_variants,
        &phenotypes_single,
        &covariates_full,
        &final_indices,
    ) {
        Ok(b) => b,
        Err(e) => {
            debug!("covariate preflight: block build failed for '{}' ancestry '{}' chr '{}' ({e}); not acting", phenotype.id, sample_set_id, chromosome);
            return None;
        }
    };
    Some((
        block.covariates,
        block.phenotypes.column(0).to_owned(),
        loco_offset,
    ))
}

/// Classify a single `(sample_set, phenotype, chromosome)` covariate-only
/// **standard** design: fit the same `(X, y)` the precompute would and run
/// [`crate::covariate_preflight::classify`]. `Some(kind)` for an unfittable
/// design, `None` for a healthy one (or if the inputs could not be built).
///
/// Test-only: production decides classification through [`preflight_decision`],
/// which also remediates and records. This isolates the classify step for unit
/// tests on hand-built designs.
#[cfg(test)]
pub(super) fn classify_pair(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    chromosome: &str,
    sample_set_id: &str,
    ancestry_filter: Option<&Bitmap>,
) -> Option<crate::covariate_preflight::PreflightFailureKind> {
    let (cov_sub, phenotype_array, loco_offset) = build_preflight_inputs(
        processor,
        phenotype,
        chromosome,
        sample_set_id,
        ancestry_filter,
    )?;
    let fit_result = super::super::logistic_null_model_fit::fit_logistic_null(
        &phenotype_array,
        &cov_sub,
        loco_offset.as_ref(),
    );
    let verdict = super::super::logistic_null_model_fit::null_fit_verdict(&fit_result);
    crate::covariate_preflight::classify(&cov_sub, &phenotype_array, verdict)
}

/// What the preflight decided for one pair. The precompute loop acts on this:
/// `Proceed`/`Remediate` fall through to the fits (the latter with a reduced
/// design); `Skip` records `CovariatePreflightSkipped` and bypasses both fits.
pub(super) enum PreflightDecision {
    /// Fit the full design — phase off, inputs unbuildable, or a healthy /
    /// geometrically-sound pair.
    Proceed,
    /// Fit the reduced design: columns were dropped to remediate, and the
    /// reduced design is fittable.
    Remediate(crate::covariate_preflight::EffectiveCovariateDesign),
    /// Skip both fits and record the pair as `CovariatePreflightSkipped`.
    Skip(crate::covariate_preflight::PreflightFailureKind),
}

/// Decide the preflight action for one pair and record its run-metadata outcome.
///
/// Remediable pathologies are remediated by dropping columns when that yields a
/// fittable reduced design (`Remediate`); a remediable pathology that dropping
/// cannot resolve, and every detect-only pathology, is skipped (`Skip`). The
/// per-`(sample_set, phenotype, chromosome)` ledger fan-out differs between the
/// precompute paths, so it stays at the call site; only the run-metadata
/// outcome (collapsed per `(sample_set, phenotype)`) is recorded here.
fn preflight_decision(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    chromosome: &str,
    sample_set_id: &str,
    ancestry_filter: Option<&Bitmap>,
) -> PreflightDecision {
    use crate::covariate_preflight::RemediationOutcome;
    if !processor.covariate_preflight_enabled() {
        return PreflightDecision::Proceed;
    }
    let (cov_sub, phenotype_array, loco_offset) = match build_preflight_inputs(
        processor,
        phenotype,
        chromosome,
        sample_set_id,
        ancestry_filter,
    ) {
        Some(v) => v,
        None => return PreflightDecision::Proceed,
    };
    let fit_result = super::super::logistic_null_model_fit::fit_logistic_null(
        &phenotype_array,
        &cov_sub,
        loco_offset.as_ref(),
    );
    let verdict = super::super::logistic_null_model_fit::null_fit_verdict(&fit_result);
    // A response LOCO trimming left constant is not a covariate problem. The
    // standard fit records it as degenerate. This stays in front of the
    // column screen: a constant response is not low contrast.
    if matches!(
        verdict,
        crate::covariate_preflight::NullFitVerdict::ConstantResponse
    ) {
        return PreflightDecision::Proceed;
    }
    // One screen of this phenotype's fit cohort. The engine does not know
    // which ancestry or phenotype produced the matrix.
    let screen = crate::covariate_preflight::screen_binary_design(
        &cov_sub,
        &phenotype_array,
        loco_offset.as_ref(),
        |reduced| {
            // The low-contrast drop did not change the design, so the fit
            // already classified it. A real drop is classified by the same
            // null fitter, not by a second regression implementation.
            let reduced_verdict = if reduced.ncols() == cov_sub.ncols() {
                verdict
            } else {
                let reduced_fit = super::super::logistic_null_model_fit::fit_logistic_null(
                    &phenotype_array,
                    reduced,
                    loco_offset.as_ref(),
                );
                super::super::logistic_null_model_fit::null_fit_verdict(&reduced_fit)
            };
            crate::covariate_preflight::classify(reduced, &phenotype_array, reduced_verdict)
        },
    );
    let kind = match screen.classification {
        Some(k) => k,
        None if screen.low_contrast_dropped.is_empty() => return PreflightDecision::Proceed,
        None => crate::covariate_preflight::PreflightFailureKind::LowContrast,
    };

    if kind.is_remediable() {
        let design = screen.design;
        // Only treat it as remediated when dropping columns actually produced a
        // fittable reduced design. A resolved-but-empty design (the pathology was
        // flagged but nothing is droppable) or an exhausted drop budget is not a
        // remediation: the pair is skipped, exactly as an un-flagged failure would
        // be, so enabling the phase never turns a fittable pair into a failure.
        if design.resolved && !design.dropped_columns.is_empty() {
            processor.record_preflight_remediation(
                sample_set_id,
                &phenotype.id,
                kind,
                RemediationOutcome::Remediated,
                design.dropped_columns.clone(),
            );
            return PreflightDecision::Remediate(design);
        }
        // No column drop rescued the fit, and for a separated fit the
        // covariates are not separable on their own, so the cause is not one
        // the preflight can name: offsets, or the response itself. The
        // standard fit records it as degenerate.
        use crate::covariate_preflight::NullFitVerdict;
        let covariates_not_separable = design.resolved && design.dropped_columns.is_empty();
        if matches!(verdict, NullFitVerdict::Degenerate)
            || (covariates_not_separable && matches!(verdict, NullFitVerdict::Separated))
        {
            return PreflightDecision::Proceed;
        }
        processor.record_preflight_remediation(
            sample_set_id,
            &phenotype.id,
            kind,
            RemediationOutcome::Unrescuable,
            Vec::new(),
        );
        PreflightDecision::Skip(kind)
    } else {
        processor.record_preflight_remediation(
            sample_set_id,
            &phenotype.id,
            kind,
            RemediationOutcome::SkippedDetectOnly,
            Vec::new(),
        );
        PreflightDecision::Skip(kind)
    }
}

/// Pure mapping from a pair's preflight decision and its null-fit outcomes to the
/// error-ledger records the precompute loop must emit, in order. The two precompute
/// paths differ only in fan-out (one record per planned chromosome in the non-LOCO
/// path, one per `(sample_set, phenotype, chromosome)` triplet under LOCO), so each
/// applies these records through its own recorder; the decision-to-records mapping
/// is identical and lives here.
///
/// `Skip` emits exactly one `CovariatePreflightSkipped` and ignores the fit outcomes
/// (a skipped pair is never fit, so callers pass `None`). `Proceed`/`Remediate` emit
/// one failure record per errored fit and never emit `CovariatePreflightSkipped`, so
/// a remediated pair whose reduced fit fails is recorded once as
/// `StandardNullModelFitFailed` (or `DegenerateNullModel`) -- not double-recorded,
/// and never as a skip.
fn preflight_ledger_records(
    decision: &PreflightDecision,
    standard_result: Option<&Result<(), NullModelError>>,
    firth_result: Option<&Result<(), NullModelError>>,
) -> Vec<(super::super::entities::GwasErrorKind, String)> {
    use super::super::entities::GwasErrorKind;
    match decision {
        PreflightDecision::Skip(kind) => vec![(
            GwasErrorKind::CovariatePreflightSkipped,
            format!("covariate preflight: {kind:?}"),
        )],
        PreflightDecision::Proceed | PreflightDecision::Remediate(_) => {
            let mut records = Vec::new();
            if let Some(Err(e)) = standard_result {
                let kind = match e {
                    NullModelError::Unusable(_) => GwasErrorKind::DegenerateNullModel,
                    NullModelError::Failed(_) => GwasErrorKind::StandardNullModelFitFailed,
                };
                records.push((kind, e.to_string()));
            }
            if let Some(Err(e)) = firth_result {
                records.push((GwasErrorKind::FirthNullModelPrecomputeFailed, e.to_string()));
            }
            records
        }
    }
}

/// Master samples a null model for `ancestry_filter` may use before any
/// phenotype or LOCO restriction: inside the ancestry, inside the
/// covariate-present mask, and with a finite covariate row.
///
/// The mask is the analyzed cohort. `--allow-missing-covariates` leaves a
/// NaN row for a dropped sample, but a row can also be finite and still be
/// outside that mask. Counting only finite cells would keep those samples.
pub(crate) fn null_model_eligible_samples(
    processor: &VectorizedBatchProcessor,
    ancestry_filter: Option<&Bitmap>,
) -> Bitmap {
    let n_master = processor.master_sample_ids.len() as u32;
    let present = processor.covariate_present_mask();
    // `filter`, not `take_while`: a hole at the start of an ancestry (the
    // first AFR samples missing a covariate) must not drop the rest.
    let candidate_indices: Vec<usize> = match ancestry_filter {
        Some(ancestry) => ancestry
            .iter()
            .filter(|&idx| idx < n_master && present.contains(idx))
            .map(|idx| idx as usize)
            .collect(),
        None => present
            .iter()
            .filter(|&idx| idx < n_master)
            .map(|idx| idx as usize)
            .collect(),
    };
    let eligible = match processor.covariate_matrix.as_ref() {
        Some(covariates) => {
            super::shared::filter_indices_with_finite_covariates(covariates, &candidate_indices)
        }
        None => candidate_indices,
    };
    eligible.into_iter().map(|idx| idx as u32).collect()
}

pub(super) fn get_valid_samples_for_null_model(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    chromosome: &str,
    sample_set_id: &str,
    ancestry_filter: Option<&Bitmap>,
) -> Result<(Vec<usize>, Option<Array1<f64>>), String> {
    let included_indices: Vec<usize> = null_model_eligible_samples(processor, ancestry_filter)
        .andnot(&phenotype.missing)
        .iter()
        .map(|idx| idx as usize)
        .collect();

    let Some(master) = processor.loco_master() else {
        return Ok((included_indices, None));
    };

    // The unified coverage filter has already vetoed any pair without offsets,
    // so a failure here is a real corruption signal (chromosome dropped after
    // load, repo mutated mid-run, etc.) and must surface rather than silently
    // degrading to a no-offset fit. `included_indices` are already master
    // positions, so read the resident vector instead of hashing sample ids.
    let unavailable = |e: String| {
        format!(
            "LOCO offsets unexpectedly unavailable after coverage filter for phenotype '{}' ancestry '{}' chromosome '{}': {}",
            phenotype.id, sample_set_id, chromosome, e
        )
    };
    let loco_offsets = processor.loco_offsets(chromosome).map_err(unavailable)?;
    let (offsets, has_offset) = loco_offsets
        .dense_offsets(sample_set_id, &phenotype.id, chromosome, master)
        .map_err(unavailable)?;

    let mut filtered_indices = Vec::new();
    let mut finite_offsets = Vec::new();
    for &idx in &included_indices {
        if has_offset.contains(idx as u32) && offsets[idx].is_finite() {
            filtered_indices.push(idx);
            finite_offsets.push(offsets[idx]);
        }
    }
    if filtered_indices.is_empty() {
        return Err(format!(
            "LOCO offsets unexpectedly unavailable after coverage filter for phenotype '{}' ancestry '{}' chromosome '{}': No samples have LOCO offsets for phenotype '{}' chromosome '{}'",
            phenotype.id, sample_set_id, chromosome, phenotype.id, chromosome
        ));
    }
    Ok((filtered_indices, Some(Array1::from_vec(finite_offsets))))
}

pub(super) fn fit_standard_null_model(
    phenotype_array: &Array1<f64>,
    cov_sub: &Array2<f64>,
    loco_offset: Option<&Array1<f64>>,
    final_indices: &[usize],
    kept_columns: Option<Vec<usize>>,
) -> Result<NullModel, NullModelError> {
    let null_fit = super::super::logistic_null_model_fit::fit_logistic_null(
        phenotype_array,
        cov_sub,
        loco_offset,
    )?;

    let logistic_fit = super::super::logistic_null_model_fit::LogisticNullFit {
        residuals: null_fit.residuals,
        weights: null_fit.weights,
        inv_xt_w_x: null_fit.inv_xt_w_x,
        dense_indexing: super::super::logistic_null_model_fit::DenseIndexMap::from_dense_indices(
            final_indices,
        ),
        diagnostics: null_fit.diagnostics,
        // `cov_sub` was already reduced to `kept_columns` by the caller, so
        // `inv_xt_w_x` is k×k; record the design-matrix columns it spans so the
        // score-path projection slices the matching columns out of the full
        // covariate matrix. `None` = identity (unchanged width).
        kept_columns,
    };

    Ok(NullModel::Logistic(logistic_fit))
}

pub(super) fn fit_firth_null_model(
    processor: &VectorizedBatchProcessor,
    phenotype_array: &Array1<f64>,
    cov_sub: &Array2<f64>,
    loco_offset: Option<&Array1<f64>>,
    final_indices: &[usize],
) -> Result<NullModel, String> {
    let firth_proc = processor
        .firth_processor
        .as_ref()
        .ok_or("Firth processor not available")?;

    let mask = Array1::from_elem(phenotype_array.len(), true);
    let firth_offsets = firth_proc
        .solver
        .fit_null_model(
            phenotype_array.view(),
            cov_sub.view(),
            mask.view(),
            loco_offset.map(|o| o.view()),
            true,
            &firth_proc.config,
        )
        .ok_or("Firth null model failed to converge")?;

    let firth_fit = super::super::entities::FirthNullFit {
        firth_offset: firth_offsets,
        dense_indexing: super::super::logistic_null_model_fit::DenseIndexMap::from_dense_indices(
            final_indices,
        ),
    };

    Ok(NullModel::Firth(firth_fit))
}

/// The all-samples warm-up fits. LOCO fits are made per chromosome scope, by
/// [`fit_loco_null_models_in_scope`].
pub(super) fn precompute_null_models(
    processor: &VectorizedBatchProcessor,
    phenotypes: &[PhenotypeBitmap],
) -> Result<(), Box<dyn Error>> {
    if processor.loco.is_some() {
        info!("LOCO mode: null models are fit per sample set when each chromosome's scope opens");
        return Ok(());
    }
    precompute_standard_null_models(processor, phenotypes)?;
    if !processor.firth_fallback_enabled() {
        return Ok(());
    }
    precompute_firth_null_models(processor, phenotypes)
}

pub(super) fn precompute_standard_null_models(
    processor: &VectorizedBatchProcessor,
    phenotypes: &[PhenotypeBitmap],
) -> Result<(), Box<dyn Error>> {
    if processor.loco.is_some() {
        return Ok(());
    }
    precompute_phenotype_only_null_models(processor, phenotypes)
}

fn precompute_firth_null_models(
    processor: &VectorizedBatchProcessor,
    phenotypes: &[PhenotypeBitmap],
) -> Result<(), Box<dyn Error>> {
    if phenotypes.is_empty() {
        return Err("No phenotypes provided".into());
    }

    let start_time = std::time::Instant::now();
    info!(
        "Precomputing Firth null models for {} phenotypes in parallel",
        phenotypes.len()
    );

    let total_models = std::sync::atomic::AtomicUsize::new(0);
    let placeholder_chromosome = "";
    let sample_set_id = "all_samples";

    #[cfg_attr(not(feature = "otel"), allow(clippy::let_unit_value))]
    let otel_cx = otel_capture_context!();
    #[cfg(feature = "otel")]
    let tracing_parent = tracing::Span::current();
    empiroar_core::cancel::check_cancelled()?;
    phenotypes.par_iter().for_each(|phenotype| {
        #[cfg(feature = "otel")]
        let _parent_span = tracing_parent.clone();
        #[cfg(feature = "otel")]
        let _entered = _parent_span.enter();
        otel_attach_context!(otel_cx);
        let mut phenotype_valid_samples = processor.full_sample_set.clone();
        phenotype_valid_samples.andnot_inplace(&phenotype.missing);

        let n_valid = phenotype_valid_samples.cardinality() as usize;
        if n_valid < 10 {
            debug!(
                "Phenotype '{}' ancestry '{}' has {} valid samples - insufficient for Firth null model",
                phenotype.id, sample_set_id, n_valid
            );
            return;
        }

        // A Firth model is only useful next to a usable standard model; an
        // unusable standard fit is never score-tested, so it gets no Firth fit.
        let standard_key =
            VectorizedBatchProcessor::null_model_cache_key("standard", &phenotype.id, sample_set_id);
        if !processor.slice_null_fits.models.contains_key(&standard_key) {
            return;
        }
        match compute_and_cache_null_model(
            processor,
            phenotype,
            placeholder_chromosome,
            sample_set_id,
            None,
            true,
            // No preflight on the all-samples warm-up; remediation is decided
            // per ancestry where the real per-(sample_set, chromosome) fits run.
            None,
        ) {
            Ok(_) => {
                total_models.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Err(e) => {
                warn!("Failed to precompute Firth null model for {}: {}", phenotype.id, e);
            }
        }
    });

    let total_models = total_models.load(std::sync::atomic::Ordering::Relaxed);
    let total_time = start_time.elapsed();
    if total_models > 0 {
        info!(
            "Precomputed {} Firth null models for {} phenotypes in {:.2?} ({:.1?}/phenotype)",
            total_models,
            phenotypes.len(),
            total_time,
            total_time / phenotypes.len() as u32
        );
    } else {
        info!(
            "No Firth null models precomputed for {} phenotypes",
            phenotypes.len()
        );
    }

    Ok(())
}

fn precompute_phenotype_only_null_models(
    processor: &VectorizedBatchProcessor,
    phenotypes: &[PhenotypeBitmap],
) -> Result<(), Box<dyn Error>> {
    if phenotypes.is_empty() {
        return Err("No phenotypes provided".into());
    }

    if !processor.slice_null_fits.models.is_empty() {
        debug!("Null models already precomputed");
        return Ok(());
    }

    let start_time = std::time::Instant::now();
    info!(
        "Precomputing null models for {} phenotypes in parallel",
        phenotypes.len()
    );

    let total_models = std::sync::atomic::AtomicUsize::new(0);
    let placeholder_chromosome = "";
    let sample_set_id = "all_samples";

    #[cfg_attr(not(feature = "otel"), allow(clippy::let_unit_value))]
    let otel_cx = otel_capture_context!();
    #[cfg(feature = "otel")]
    let tracing_parent = tracing::Span::current();
    empiroar_core::cancel::check_cancelled()?;
    phenotypes.par_iter().for_each(|phenotype| {
        #[cfg(feature = "otel")]
        let _parent_span = tracing_parent.clone();
        #[cfg(feature = "otel")]
        let _entered = _parent_span.enter();
        otel_attach_context!(otel_cx);
        let mut phenotype_valid_samples = processor.full_sample_set.clone();
        phenotype_valid_samples.andnot_inplace(&phenotype.missing);

        let n_valid = phenotype_valid_samples.cardinality() as usize;
        if n_valid < 10 {
            debug!(
                "Phenotype '{}' ancestry '{}' has {} valid samples - insufficient for null model, will use Fisher's exact test",
                phenotype.id, sample_set_id, n_valid
            );
            return;
        }

        match compute_and_cache_null_model(
            processor,
            phenotype,
            placeholder_chromosome,
            sample_set_id,
            None,
            false,
            // No preflight on the all-samples warm-up (see firth warm-up above).
            None,
        ) {
            Ok(_) => {
                total_models.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                debug!("Cached null model for '{}' ({} valid samples)", phenotype.id, n_valid);
            }
            // The per-ancestry precompute refits and warns once for an
            // unusable model; the warm-up only notes it.
            Err(e) if e.leaves_no_usable_model() => {
                debug!("Unusable all-samples standard null model for {}: {}", phenotype.id, e);
            }
            Err(e) => {
                warn!("Failed to precompute standard null model for {}: {}", phenotype.id, e);
            }
        }
    });

    let total_models = total_models.load(std::sync::atomic::Ordering::Relaxed);
    let total_time = start_time.elapsed();
    if total_models > 0 {
        info!(
            "Precomputed {} null models for {} phenotypes in {:.2?} ({:.1?}/phenotype)",
            total_models,
            phenotypes.len(),
            total_time,
            total_time / phenotypes.len() as u32
        );
    } else {
        warn!(
            "No null models precomputed for {} phenotypes (insufficient samples for regression-based tests). Binary traits will use Fisher's exact test instead.",
            phenotypes.len()
        );
    }

    Ok(())
}

/// Fit (and time) the standard + optional Firth null model pair for one
/// `(phenotype, chromosome)` work item, honoring the preflight `decision`.
///
/// Shared by the non-LOCO and LOCO precompute paths, which differ only in the
/// chromosome value (a placeholder `""` vs. a real chromosome) and otherwise run
/// identical fit/timing/counter orchestration. `Skip` bypasses both fits and
/// returns `(None, None)`; `Remediate` carries the reduced design into both fits.
/// A standard fit that leaves no usable model is recorded on the processor for
/// block setup, and the Firth fit, which would be fit on the same collapsed
/// design, is skipped. The returned tuple feeds `preflight_ledger_records` at
/// the call site.
#[allow(clippy::too_many_arguments)]
fn fit_and_time_null_model_pair(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    chromosome: &str,
    sample_set_id: &str,
    ancestry_bitmap: Option<&Bitmap>,
    decision: &PreflightDecision,
    enable_firth: bool,
    timing_accumulator: &SampleSetTestTimingAccumulator,
    total_models: &std::sync::atomic::AtomicUsize,
) -> (
    Option<Result<(), NullModelError>>,
    Option<Result<(), NullModelError>>,
) {
    // Non-LOCO fits use a placeholder chromosome (""); omit it from warnings so
    // the message reads cleanly instead of dangling a "chromosome " with no value.
    let chr_part = if chromosome.is_empty() {
        String::new()
    } else {
        format!(" chromosome {chromosome}")
    };

    match decision {
        PreflightDecision::Skip(_) => (None, None),
        proceeding => {
            let design = match proceeding {
                PreflightDecision::Remediate(d) => Some(d),
                _ => None,
            };

            let standard_start = std::time::Instant::now();
            let standard_result = compute_and_cache_null_model(
                processor,
                phenotype,
                chromosome,
                sample_set_id,
                ancestry_bitmap,
                false,
                design,
            )
            .map(|_| ());
            let unusable = match &standard_result {
                Ok(()) => {
                    timing_accumulator
                        .add_score_null_fit_lookup_or_prepare(standard_start.elapsed());
                    total_models.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    false
                }
                Err(e) if e.leaves_no_usable_model() => {
                    let outcome = match processor.config.fisher.decide(
                        super::FisherOpportunity::NoNullModel {
                            companion: processor.config.fe_score_row_mode,
                        },
                    ) {
                        super::FisherDecision::Emit { .. } => "writing Fisher-only rows",
                        super::FisherDecision::Decline => "skipping it",
                    };
                    warn!(
                        "Unusable standard null model for {}{} ancestry {}, {}: {}",
                        phenotype.id, chr_part, sample_set_id, outcome, e
                    );
                    processor.record_unusable_null_model(
                        &phenotype.id,
                        sample_set_id,
                        chromosome,
                        &e.to_string(),
                    );
                    true
                }
                Err(e) => {
                    warn!(
                        "Failed to precompute standard null model for {}{} ancestry {}: {}",
                        phenotype.id, chr_part, sample_set_id, e
                    );
                    false
                }
            };

            let firth_result = if enable_firth && !unusable {
                let firth_start = std::time::Instant::now();
                let firth_result = compute_and_cache_null_model(
                    processor,
                    phenotype,
                    chromosome,
                    sample_set_id,
                    ancestry_bitmap,
                    true,
                    design,
                )
                .map(|_| ());
                match &firth_result {
                    Ok(()) => {
                        timing_accumulator
                            .add_firth_null_fit_lookup_or_prepare(firth_start.elapsed());
                        total_models.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    Err(e) => warn!(
                        "Failed to precompute Firth null model for {}{} ancestry {}: {}",
                        phenotype.id, chr_part, sample_set_id, e
                    ),
                }
                Some(firth_result)
            } else {
                None
            };

            (Some(standard_result), firth_result)
        }
    }
}

/// Fit `phenotypes` for `sample_set_id` for the slice now without LOCO, or
/// plan them for each chromosome scope under LOCO, where
/// [`fit_loco_null_models_in_scope`] fits them when the scope opens. The
/// one entry point, so a caller cannot fit LOCO pairs without offsets or
/// slice pairs with them.
pub(super) fn fit_null_models(
    processor: &VectorizedBatchProcessor,
    phenotypes: &[PhenotypeBitmap],
    sample_set_id: &str,
    ancestry_bitmap: Option<&Bitmap>,
    genetic_data_chromosomes: Option<&std::collections::HashSet<String>>,
) -> Result<(), Box<dyn Error>> {
    if processor.loco.is_some() {
        let mut plan = processor
            .loco_fit_plan
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Arc::make_mut(&mut plan).plan(
            phenotypes,
            sample_set_id,
            ancestry_bitmap,
            genetic_data_chromosomes,
        );
        Ok(())
    } else {
        info!(
            "   Precomputing {} phenotypes for ancestry '{}' in parallel (non-LOCO mode)",
            phenotypes.len(),
            sample_set_id
        );

        let start_time = std::time::Instant::now();
        let total_models = std::sync::atomic::AtomicUsize::new(0);
        let placeholder_chromosome = "";
        let enable_firth = processor.firth_fallback_enabled();
        let timing_accumulator = processor.get_or_create_test_timing_accumulator(sample_set_id);

        // Build the per-run interner-backed `Arc<str>` set for the
        // chromosome fan-out exactly once. The non-LOCO null model is shared
        // across chromosomes, so a single null-fit failure fans out into one
        // ledger record per planned chromosome -- matching the per-chromosome
        // shape of the LOCO precompute path.
        let interner = processor.string_interner();
        let sample_set_arc = interner.intern(sample_set_id);
        let chromosome_arcs: Vec<Arc<str>> = genetic_data_chromosomes
            .map(|set| {
                let mut chroms: Vec<&String> = set.iter().collect();
                chroms.sort();
                chroms.iter().map(|c| interner.intern(c)).collect()
            })
            .unwrap_or_default();
        let recorder = processor.error_recorder().clone();

        #[cfg_attr(not(feature = "otel"), allow(clippy::let_unit_value))]
        let otel_cx = otel_capture_context!();
        #[cfg(feature = "otel")]
        let tracing_parent = tracing::Span::current();
        empiroar_core::cancel::check_cancelled()?;
        phenotypes.par_iter().for_each(|phenotype| {
            #[cfg(feature = "otel")]
            let _parent_span = tracing_parent.clone();
            #[cfg(feature = "otel")]
            let _entered = _parent_span.enter();
            otel_attach_context!(otel_cx);

            // Covariate-preflight (flag-gated): decide this pair's disposition
            // BEFORE fitting. `Skip` bypasses both fits; `Remediate` carries the
            // reduced design fit below; `Proceed` fits the full design.
            // `preflight_ledger_records` maps the decision and fit outcomes to the
            // ledger records emitted here, fanned across the planned chromosomes (a
            // skip never falls through to StandardNullModelFitFailed).
            let decision = preflight_decision(
                processor,
                phenotype,
                placeholder_chromosome,
                sample_set_id,
                ancestry_bitmap,
            );
            let (standard_result, firth_result) = fit_and_time_null_model_pair(
                processor,
                phenotype,
                placeholder_chromosome,
                sample_set_id,
                ancestry_bitmap,
                &decision,
                enable_firth,
                &timing_accumulator,
                &total_models,
            );

            // The non-LOCO null model is shared across chromosomes, so each record
            // fans out into one ledger entry per planned chromosome (nothing to fan
            // when no chromosome was planned).
            if !chromosome_arcs.is_empty() {
                let records = preflight_ledger_records(
                    &decision,
                    standard_result.as_ref(),
                    firth_result.as_ref(),
                );
                if !records.is_empty() {
                    let phenotype_arc = interner.intern(&phenotype.id);
                    for (kind, detail) in records {
                        super::super::error_ledger::record_chromosome_fanout(
                            recorder.as_ref(),
                            &sample_set_arc,
                            &phenotype_arc,
                            &chromosome_arcs,
                            kind,
                            Some(&detail),
                        );
                    }
                }
            }
        });

        let elapsed = start_time.elapsed();
        let total_models = total_models.load(std::sync::atomic::Ordering::Relaxed);
        info!(
            "   Precomputed {} null models for ancestry '{}' in {:.2?}",
            total_models, sample_set_id, elapsed
        );
        Ok(())
    }
}

/// Under LOCO, each set's binary phenotypes of the slice, fit when each
/// chromosome's scope opens. Replaced per set by [`fit_null_models`] at the
/// start of a pass and cleared with the set's caches at its end.
#[derive(Clone, Default)]
pub(super) struct LocoFitPlan {
    sets: Vec<PlannedSet>,
    genetic_data_chromosomes: Option<std::collections::HashSet<String>>,
}

#[derive(Clone)]
struct PlannedSet {
    sample_set_id: String,
    ancestry: Option<Bitmap>,
    phenotypes: Vec<PhenotypeBitmap>,
}

impl LocoFitPlan {
    fn plan(
        &mut self,
        phenotypes: &[PhenotypeBitmap],
        sample_set_id: &str,
        ancestry: Option<&Bitmap>,
        genetic_data_chromosomes: Option<&std::collections::HashSet<String>>,
    ) {
        self.clear_sample_set(sample_set_id);
        self.sets.push(PlannedSet {
            sample_set_id: sample_set_id.to_string(),
            ancestry: ancestry.cloned(),
            phenotypes: phenotypes.to_vec(),
        });
        self.genetic_data_chromosomes = genetic_data_chromosomes.cloned();
    }

    pub(super) fn clear_sample_set(&mut self, sample_set_id: &str) {
        self.sets.retain(|set| set.sample_set_id != sample_set_id);
    }

    #[cfg(test)]
    pub(super) fn planned_set_count(&self) -> usize {
        self.sets.len()
    }

    /// Whether `sample_set_id`'s binary work was planned for the slice,
    /// even with nothing to fit.
    pub(super) fn has_set(&self, sample_set_id: &str) -> bool {
        self.sets
            .iter()
            .any(|set| set.sample_set_id == sample_set_id)
    }

    /// The binary phenotypes planned for `sample_set_id`.
    pub(super) fn phenotype_ids<'a>(
        &'a self,
        sample_set_id: &'a str,
    ) -> impl Iterator<Item = &'a str> {
        self.sets
            .iter()
            .filter(move |set| set.sample_set_id == sample_set_id)
            .flat_map(|set| set.phenotypes.iter().map(|phenotype| phenotype.id.as_str()))
    }
}

/// Fit the planned `(set, phenotype)` pairs `scores` keeps on the open
/// scope's chromosome, into that scope, which releases them when it closes,
/// and return how many models were stored. The offsets, and so the fits, differ by chromosome.
/// All pairs share one parallel loop, so a slice narrower than the pool still
/// fills it. A scope whose chromosome is not among the planned genetic-data
/// chromosomes fits nothing.
pub(super) fn fit_loco_null_models_in_scope(
    processor: &VectorizedBatchProcessor,
    plan: &LocoFitPlan,
    scores: &dyn Fn(&str, &str) -> bool,
) -> Result<usize, Box<dyn Error>> {
    let scope = processor
        .chromosome_scope
        .current()
        .ok_or("internal error: no chromosome scope is open for LOCO null fits")?;
    let chromosome = scope.chromosome();
    let pairs: Vec<(usize, &PhenotypeBitmap)> = plan
        .sets
        .iter()
        .enumerate()
        .flat_map(|(set_idx, set)| {
            set.phenotypes
                .iter()
                .filter(|phenotype| scores(&set.sample_set_id, &phenotype.id))
                .map(move |phenotype| (set_idx, phenotype))
        })
        .collect();
    let off_plan = plan
        .genetic_data_chromosomes
        .as_ref()
        .is_some_and(|chromosomes| !chromosomes.contains(chromosome));
    if pairs.is_empty() || off_plan {
        return Ok(0);
    }

    let total_models = std::sync::atomic::AtomicUsize::new(0);
    let enable_firth = processor.firth_fallback_enabled();
    let recorder = processor.error_recorder().clone();
    let interner = processor.string_interner();
    let chromosome_arc = interner.intern(chromosome);
    let per_set: Vec<(Arc<str>, Arc<SampleSetTestTimingAccumulator>)> = plan
        .sets
        .iter()
        .map(|set| {
            (
                interner.intern(&set.sample_set_id),
                processor.get_or_create_test_timing_accumulator(&set.sample_set_id),
            )
        })
        .collect();

    #[cfg_attr(not(feature = "otel"), allow(clippy::let_unit_value))]
    let otel_cx = otel_capture_context!();
    #[cfg(feature = "otel")]
    let tracing_parent = tracing::Span::current();

    pairs.par_iter().for_each(|&(set_idx, phenotype)| {
        if empiroar_core::cancel::is_cancelled() {
            return;
        }
        #[cfg(feature = "otel")]
        let _parent_span = tracing_parent.clone();
        #[cfg(feature = "otel")]
        let _entered = _parent_span.enter();
        otel_attach_context!(otel_cx);
        let set = &plan.sets[set_idx];
        let (sample_set_arc, timing_accumulator) = &per_set[set_idx];

        // Covariate-preflight (flag-gated, LOCO: per chromosome): decide this
        // triplet's disposition BEFORE fitting. `Skip` bypasses both fits;
        // `Remediate` carries the per-triplet reduced design fit below; `Proceed`
        // fits the full design. `preflight_ledger_records` maps the decision and fit
        // outcomes to the ledger records emitted here, one per `(ss, pheno, chr)`
        // triplet (a skip never falls through to StandardNullModelFitFailed).
        let decision = preflight_decision(
            processor,
            phenotype,
            chromosome,
            &set.sample_set_id,
            set.ancestry.as_ref(),
        );
        let (standard_result, firth_result) = fit_and_time_null_model_pair(
            processor,
            phenotype,
            chromosome,
            &set.sample_set_id,
            set.ancestry.as_ref(),
            &decision,
            enable_firth,
            timing_accumulator,
            &total_models,
        );

        let records =
            preflight_ledger_records(&decision, standard_result.as_ref(), firth_result.as_ref());
        if !records.is_empty() {
            let triplet = super::super::entities::GwasWorkUnit::new(
                Arc::clone(sample_set_arc),
                interner.intern(&phenotype.id),
                Arc::clone(&chromosome_arc),
            );
            for (kind, detail) in records {
                recorder.record(&triplet, kind, Some(&detail));
            }
        }
    });
    empiroar_core::cancel::check_cancelled()?;
    Ok(total_models.load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::{preflight_ledger_records, NullFitError, NullModelError, PreflightDecision};
    use crate::covariate_preflight::{
        EffectiveCovariateDesign, PreflightFailureKind, RemediationReason,
    };
    use crate::entities::GwasErrorKind;

    /// A representative successfully-remediated design (intercept + one kept column,
    /// one dropped). `preflight_ledger_records` only matches the decision variant, so
    /// the field values are immaterial -- this just builds a `Remediate` value.
    fn remediated_design() -> EffectiveCovariateDesign {
        EffectiveCovariateDesign {
            kept_columns: vec![0, 1],
            dropped_columns: vec![2],
            reason: RemediationReason::RankDeficiency,
            resolved: true,
        }
    }

    /// The gap the extraction exists to cover: a pair was remediated (metadata
    /// already recorded `remediated`), but the reduced standard fit then errored. The
    /// only record must be a single `StandardNullModelFitFailed` -- never a
    /// `CovariatePreflightSkipped`, and never both.
    #[test]
    fn remediate_then_standard_fit_error_records_only_standard_failure() {
        let decision = PreflightDecision::Remediate(remediated_design());
        let standard: Result<(), NullModelError> =
            Err(NullModelError::Failed("Failed to invert X'WX".to_string()));

        let records = preflight_ledger_records(&decision, Some(&standard), None);

        assert_eq!(
            records,
            vec![(
                GwasErrorKind::StandardNullModelFitFailed,
                "Failed to invert X'WX".to_string()
            )]
        );
        assert_eq!(records.len(), 1, "no double-record");
        assert!(
            !records
                .iter()
                .any(|(kind, _)| *kind == GwasErrorKind::CovariatePreflightSkipped),
            "a remediated-then-failed pair is never recorded as skipped"
        );
    }

    /// `Skip` records exactly one `CovariatePreflightSkipped` and ignores the fit
    /// outcomes -- a skipped pair is never fit, so even a (hypothetical) error result
    /// must not turn into a fit-failure record.
    #[test]
    fn skip_records_single_preflight_skipped_ignoring_fits() {
        let decision = PreflightDecision::Skip(PreflightFailureKind::ConstantResponse);
        let stray_error: Result<(), NullModelError> =
            Err(NullModelError::Failed("ignored".to_string()));

        let records = preflight_ledger_records(&decision, Some(&stray_error), Some(&stray_error));

        assert_eq!(
            records,
            vec![(
                GwasErrorKind::CovariatePreflightSkipped,
                "covariate preflight: ConstantResponse".to_string()
            )]
        );
    }

    #[test]
    fn proceed_all_ok_records_nothing() {
        let ok: Result<(), NullModelError> = Ok(());

        let records = preflight_ledger_records(&PreflightDecision::Proceed, Some(&ok), Some(&ok));

        assert!(records.is_empty());
    }

    #[test]
    fn remediate_firth_only_error_records_firth_failure() {
        let decision = PreflightDecision::Remediate(remediated_design());
        let ok: Result<(), NullModelError> = Ok(());
        let firth: Result<(), NullModelError> =
            Err(NullModelError::Failed("firth diverged".to_string()));

        let records = preflight_ledger_records(&decision, Some(&ok), Some(&firth));

        assert_eq!(
            records,
            vec![(
                GwasErrorKind::FirthNullModelPrecomputeFailed,
                "firth diverged".to_string()
            )]
        );
    }

    #[test]
    fn proceed_both_fail_records_both_standard_first() {
        let standard: Result<(), NullModelError> =
            Err(NullModelError::Failed("standard boom".to_string()));
        let firth: Result<(), NullModelError> =
            Err(NullModelError::Failed("firth boom".to_string()));

        let records =
            preflight_ledger_records(&PreflightDecision::Proceed, Some(&standard), Some(&firth));

        assert_eq!(
            records,
            vec![
                (
                    GwasErrorKind::StandardNullModelFitFailed,
                    "standard boom".to_string()
                ),
                (
                    GwasErrorKind::FirthNullModelPrecomputeFailed,
                    "firth boom".to_string()
                ),
            ]
        );
    }

    #[test]
    fn an_unusable_standard_fit_is_recorded_as_degenerate_not_as_a_fit_failure() {
        let standard: Result<(), NullModelError> = Err(NullFitError::ConstantResponse(0.0).into());

        let records = preflight_ledger_records(&PreflightDecision::Proceed, Some(&standard), None);

        assert_eq!(
            records,
            vec![(
                GwasErrorKind::DegenerateNullModel,
                "Response is constant (all values = 0)".to_string()
            )]
        );
    }

    /// A fit that leaves no model declines its work; a fit that failed for a
    /// numerical reason keeps the `standard_null_model_fit_failed` path.
    #[test]
    fn only_fits_that_leave_no_usable_model_decline_their_work() {
        let declines = |error: NullFitError| NullModelError::from(error).leaves_no_usable_model();

        assert!(declines(NullFitError::ConstantResponse(1.0)));
        assert!(declines(NullFitError::PerfectSeparation("x".into())));
        assert!(declines(NullFitError::Degenerate(Default::default())));
        assert!(!declines(NullFitError::InversionError("x".into())));
        assert!(!declines(NullFitError::NonConvergence("x".into())));
        assert!(!declines(NullFitError::DimensionError("x".into())));
    }
}

#[cfg(test)]
mod preflight_tests {
    use super::super::*;
    use crate::loco_offset_repo::{LocoOffsetData, LocoOffsetRepository};
    use croaring::Bitmap;
    use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
    use empiroar_core::phenotype::PhenotypeBitmap;
    use ndarray::Array2;
    use std::collections::HashMap;
    use std::sync::Arc;

    fn empty_phenotype_bitmap(id: &str) -> PhenotypeBitmap {
        PhenotypeBitmap {
            id: id.to_string(),
            cases: Bitmap::new(),
            missing: Bitmap::new(),
        }
    }

    /// Builds a repo with one `(sample_set_id, phenotype_id)` pair carrying the
    /// given chromosomes, each populated with the same per-sample offsets.
    fn repo_with_pair(
        sample_set_id: &str,
        phenotype_id: &str,
        chromosomes: &[&str],
        sample_offsets: &[(&str, f64)],
    ) -> LocoOffsetRepository {
        let mut repo = LocoOffsetRepository::new();
        let mut chromosome_offsets: HashMap<String, HashMap<String, f64>> = HashMap::new();
        for chr in chromosomes {
            let mut chr_map = HashMap::new();
            for (sid, value) in sample_offsets {
                chr_map.insert((*sid).to_string(), *value);
            }
            chromosome_offsets.insert((*chr).to_string(), chr_map);
        }
        let master_sample_ids: Vec<String> = sample_offsets
            .iter()
            .map(|(sample_id, _)| (*sample_id).to_string())
            .collect();
        repo.insert_for_test(
            sample_set_id.to_string(),
            phenotype_id.to_string(),
            LocoOffsetData {
                chromosome_offsets,
                sample_ids: master_sample_ids.clone(),
            },
            &master_sample_ids,
        );
        repo
    }

    // -------------------------------------------------------------------------
    // Covariate preflight (detect + skip) — non-LOCO standard precompute path
    // -------------------------------------------------------------------------

    /// Non-LOCO processor with an explicit covariate matrix; `preflight_on`
    /// toggles `--covariate-preflight-auto-remediate`. The given recorder lets a
    /// test drain the ledger afterward.
    fn build_non_loco_processor(
        n: usize,
        covariates: Array2<f64>,
        preflight_on: bool,
        recorder: Arc<crate::entities::GwasErrorRecorder>,
    ) -> VectorizedBatchProcessor {
        let master: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        let config = VectorizedBatchConfig {
            covariate_preflight_auto_remediate: preflight_on,
            ..VectorizedBatchConfig::default()
        };
        // Names matching the design-matrix columns: intercept, then cov1, cov2…
        let mut column_names = vec!["intercept".to_string()];
        column_names.extend((1..covariates.ncols()).map(|j| format!("cov{j}")));
        VectorizedBatchProcessorBuilder::new(
            master,
            config,
            recorder,
            DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(covariates, Bitmap::from_range(0..n as u32))
        .with_covariate_column_names(column_names)
        .build()
        .expect("processor construction should succeed")
    }

    /// Intercept (col 0) + a ramp covariate (col 1). With cases = the high half,
    /// the ramp perfectly separates the response.
    fn ramp_covariates(n: usize) -> Array2<f64> {
        let mut x = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            x[[i, 0]] = 1.0;
            x[[i, 1]] = i as f64;
        }
        x
    }

    fn processor_with_covariates(n: usize, covariates: Option<Bitmap>) -> VectorizedBatchProcessor {
        let builder = VectorizedBatchProcessorBuilder::new(
            (0..n).map(|i| format!("s{i}")).collect(),
            VectorizedBatchConfig::default(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        );
        match covariates {
            Some(present) => builder.with_covariates(ramp_covariates(n), present),
            None => builder,
        }
        .build()
        .expect("processor construction should succeed")
    }

    /// Every row of the ramp is finite, so a mask that excludes rows can only
    /// come back unchanged if the processor returns it rather than rescanning.
    #[test]
    fn covariate_present_mask_is_the_supplied_mask() {
        let present = Bitmap::of(&[0, 2, 5]);
        let processor = processor_with_covariates(6, Some(present.clone()));
        assert_eq!(processor.covariate_present_mask(), &present);
    }

    #[test]
    fn covariate_present_mask_without_covariates_is_every_master_sample() {
        let processor = processor_with_covariates(6, None);
        assert_eq!(
            processor.covariate_present_mask(),
            &Bitmap::from_range(0..6)
        );
    }

    /// A finite covariate row outside the present mask is not analyzed.
    /// Scanning only for finite cells would keep it.
    #[test]
    fn null_model_eligible_samples_exclude_finite_rows_outside_the_present_mask() {
        let present = Bitmap::of(&[0, 2]);
        let processor = processor_with_covariates(6, Some(present));
        let ancestry = Bitmap::of(&[0, 1, 2, 3]);
        assert_eq!(
            crate::vectorized_batch_processor::null_model::null_model_eligible_samples(
                &processor,
                Some(&ancestry),
            ),
            Bitmap::of(&[0, 2])
        );
    }

    /// Intercept (col 0) + a ramp (col 1) + an exact duplicate of the ramp
    /// (col 2). X'WX is singular, so the design is deterministically rank-
    /// deficient regardless of the response — remediation must drop the higher-
    /// indexed duplicate (col 2) and fit the surviving `[intercept, ramp]`.
    fn dup_covariates(n: usize) -> Array2<f64> {
        let mut x = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            x[[i, 0]] = 1.0;
            x[[i, 1]] = i as f64;
            x[[i, 2]] = i as f64;
        }
        x
    }

    fn phenotype_with_cases(id: &str, cases_iter: impl Iterator<Item = usize>) -> PhenotypeBitmap {
        let mut cases = Bitmap::new();
        for i in cases_iter {
            cases.add(i as u32);
        }
        PhenotypeBitmap {
            id: id.to_string(),
            cases,
            missing: Bitmap::new(),
        }
    }

    #[test]
    fn preflight_classify_pair_flags_separation_and_passes_healthy() {
        let n = 24;
        let processor = build_non_loco_processor(
            n,
            ramp_covariates(n),
            true,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
        );

        // Cases = high half ⇒ the ramp covariate separates y, so the design is
        // unfittable and must be classified as *some* failure (the exact kind —
        // separation vs non-convergence — is the engine's concern, covered by
        // covariate_preflight unit tests; here we only assert "skip vs keep").
        let separated = phenotype_with_cases("p_sep", n / 2..n);
        assert!(
            super::classify_pair(&processor, &separated, "", "pop1", None).is_some(),
            "a separated covariate-only design must be classified as unfittable",
        );

        // Alternating cases overlap the ramp ⇒ the design fits cleanly.
        let healthy = phenotype_with_cases("p_ok", (0..n).filter(|i| i % 2 == 0));
        assert_eq!(
            super::classify_pair(&processor, &healthy, "", "pop1", None),
            None,
        );
    }

    #[test]
    fn preflight_enabled_remediates_rank_deficient_pair() {
        use crate::covariate_preflight::RemediationOutcome::Remediated;
        let n = 24;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_non_loco_processor(n, dup_covariates(n), true, ledger.clone());
        // Alternating cases overlap the ramp, so once the duplicate column is
        // dropped the surviving [intercept, ramp] design fits cleanly.
        let pheno = phenotype_with_cases("p_dup", (0..n).filter(|i| i % 2 == 0));
        let chroms: std::collections::HashSet<String> = ["chr1".to_string(), "chr2".to_string()]
            .into_iter()
            .collect();

        processor
            .fit_null_models(std::slice::from_ref(&pheno), "pop1", None, Some(&chroms))
            .expect("precompute should succeed");

        // Remediated: the reduced design WAS fit and cached.
        assert!(processor.has_null_models_for_ancestry("pop1"));

        // Both the standard AND the Firth null models were fit on the SAME reduced
        // (unified) design — the shared projection feeds both hot paths, so the
        // Firth precompute must succeed at the reduced width, not just the standard.
        let std_fit = processor
            .get_precomputed_null_model(&pheno, "chr1", "pop1", false)
            .expect("standard null model cached for the remediated pair");
        assert!(matches!(&*std_fit, crate::entities::NullModel::Logistic(f)
        if f.kept_columns.as_deref() == Some(&[0, 1][..])));
        assert!(
            processor
                .get_precomputed_null_model(&pheno, "chr1", "pop1", true)
                .is_ok(),
            "Firth null model must also be precomputed at the reduced width"
        );

        // Metadata: one entry, outcome "remediated", the duplicate (cov2) dropped.
        let views = processor.preflight_remediation_views();
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].sample_set_id, "pop1");
        assert_eq!(views[0].phenotype_id, "p_dup");
        assert_eq!(views[0].outcome, Remediated);
        assert_eq!(views[0].dropped_covariates, vec!["cov2".to_string()]);

        // Ledger: a remediated pair is NOT a skip and NOT a fit failure.
        let summary = ledger.drain_into_summary();
        assert!(!summary
            .totals
            .failures_per_kind
            .contains_key("covariate_preflight_skipped"));
        assert!(!summary
            .totals
            .failures_per_kind
            .contains_key("standard_null_model_fit_failed"));
    }

    /// Intercept, a balanced 0/1 sex column, and a ramp. `sex_ones` are the
    /// only rows coded 1, so a phenotype that drops all but one of them leaves
    /// a singleton level on the fit cohort while the ancestry still varies.
    fn sex_and_ramp(n: usize, sex_ones: &[usize]) -> Array2<f64> {
        let mut x = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            x[[i, 0]] = 1.0;
            x[[i, 1]] = if sex_ones.contains(&i) { 1.0 } else { 0.0 };
            x[[i, 2]] = i as f64;
        }
        x
    }

    fn build_named_non_loco_processor(
        n: usize,
        covariates: Array2<f64>,
        column_names: Vec<String>,
        preflight_on: bool,
        recorder: Arc<crate::entities::GwasErrorRecorder>,
    ) -> VectorizedBatchProcessor {
        let master: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        let config = VectorizedBatchConfig {
            covariate_preflight_auto_remediate: preflight_on,
            ..VectorizedBatchConfig::default()
        };
        VectorizedBatchProcessorBuilder::new(
            master,
            config,
            recorder,
            DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(covariates, Bitmap::from_range(0..n as u32))
        .with_covariate_column_names(column_names)
        .build()
        .expect("processor construction should succeed")
    }

    fn sex_column_names() -> Vec<String> {
        vec![
            "intercept".to_string(),
            "sex".to_string(),
            "cov2".to_string(),
        ]
    }

    fn phenotype_missing_except(
        id: &str,
        n: usize,
        present: impl Iterator<Item = usize>,
        cases: impl Iterator<Item = usize>,
    ) -> PhenotypeBitmap {
        let present: std::collections::HashSet<usize> = present.collect();
        let mut missing = Bitmap::new();
        for i in 0..n {
            if !present.contains(&i) {
                missing.add(i as u32);
            }
        }
        let mut case_bits = Bitmap::new();
        for i in cases {
            case_bits.add(i as u32);
        }
        PhenotypeBitmap {
            id: id.to_string(),
            cases: case_bits,
            missing,
        }
    }

    /// Sex varies on the ancestry and is exactly constant on the phenotype-present
    /// rows. The level rule drops it; the failure ledger stays empty and the
    /// reduced design is what both nulls cache.
    #[test]
    fn preflight_drops_sex_constant_only_after_phenotype_missingness() {
        use crate::covariate_preflight::PreflightFailureKind::LowContrast;
        use crate::covariate_preflight::RemediationOutcome::Remediated;
        let n = 24;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_named_non_loco_processor(
            n,
            sex_and_ramp(n, &[0, 1, 2, 3]),
            sex_column_names(),
            true,
            ledger.clone(),
        );
        // The four sex=1 rows are missing, so the fit cohort is all sex=0.
        let pheno = phenotype_missing_except("p_sex", n, 4..n, (4..n).filter(|i| i % 2 == 0));
        let chroms: std::collections::HashSet<String> = ["chr1".to_string()].into_iter().collect();
        processor
            .fit_null_models(std::slice::from_ref(&pheno), "pop1", None, Some(&chroms))
            .expect("precompute should succeed");

        let views = processor.preflight_remediation_views();
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].kind, LowContrast);
        assert_eq!(views[0].outcome, Remediated);
        assert_eq!(views[0].dropped_covariates, vec!["sex".to_string()]);

        let std_fit = processor
            .get_precomputed_null_model(&pheno, "chr1", "pop1", false)
            .expect("reduced standard null is cached");
        assert!(matches!(&*std_fit, crate::entities::NullModel::Logistic(f)
        if f.kept_columns.as_deref() == Some(&[0, 2][..])));
        assert!(
            processor
                .get_precomputed_null_model(&pheno, "chr1", "pop1", true)
                .is_ok(),
            "Firth null is cached on the same reduced design"
        );

        let summary = ledger.drain_into_summary();
        assert!(
            summary.totals.failures_per_kind.is_empty(),
            "a remediated low-contrast pair is not a fit failure: {summary:?}"
        );
    }

    /// One opposite-sex sample on the fit cohort drops sex and must not be
    /// recorded as a Firth precompute failure.
    #[test]
    fn preflight_drops_sex_with_one_opposite_sample_and_does_not_fail_firth() {
        use crate::covariate_preflight::PreflightFailureKind::LowContrast;
        let n = 24;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_named_non_loco_processor(
            n,
            sex_and_ramp(n, &[0, 1, 2, 3]),
            sex_column_names(),
            true,
            ledger.clone(),
        );
        // Keep one sex=1 row (sample 0) and a balanced remainder.
        let present: Vec<usize> = std::iter::once(0).chain(4..n).collect();
        let pheno = phenotype_missing_except(
            "p_one",
            n,
            present.iter().copied(),
            present.iter().copied().filter(|i| i % 2 == 0),
        );
        let chroms: std::collections::HashSet<String> = ["chr1".to_string()].into_iter().collect();
        processor
            .fit_null_models(std::slice::from_ref(&pheno), "pop1", None, Some(&chroms))
            .expect("precompute should succeed");

        let views = processor.preflight_remediation_views();
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].kind, LowContrast);
        assert_eq!(views[0].dropped_covariates, vec!["sex".to_string()]);
        assert!(processor
            .get_precomputed_null_model(&pheno, "chr1", "pop1", true)
            .is_ok());
        let summary = ledger.drain_into_summary();
        assert!(
            !summary
                .totals
                .failures_per_kind
                .contains_key("firth_null_model_precompute_failed"),
            "{summary:?}"
        );
    }

    /// Two opposite-sex samples are not low contrast. Sex stays, and nothing
    /// is recorded.
    #[test]
    fn preflight_keeps_sex_with_two_opposite_samples() {
        let n = 24;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_named_non_loco_processor(
            n,
            sex_and_ramp(n, &[0, 1, 2, 3]),
            sex_column_names(),
            true,
            ledger.clone(),
        );
        let present: Vec<usize> = [0, 1].into_iter().chain(4..n).collect();
        let pheno = phenotype_missing_except(
            "p_two",
            n,
            present.iter().copied(),
            present.iter().copied().filter(|i| i % 2 == 0),
        );
        let chroms: std::collections::HashSet<String> = ["chr1".to_string()].into_iter().collect();
        processor
            .fit_null_models(std::slice::from_ref(&pheno), "pop1", None, Some(&chroms))
            .expect("precompute should succeed");

        assert!(processor.preflight_remediations_sorted().is_empty());
        let std_fit = processor
            .get_precomputed_null_model(&pheno, "chr1", "pop1", false)
            .expect("full design is cached");
        assert!(matches!(&*std_fit, crate::entities::NullModel::Logistic(f)
        if f.kept_columns.is_none()));
    }

    /// Flag off does not screen. The one-opposite-sample design still reaches
    /// Firth and drops nothing.
    #[test]
    fn preflight_off_one_opposite_sex_sample_fails_firth_and_drops_nothing() {
        let n = 24;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_named_non_loco_processor(
            n,
            sex_and_ramp(n, &[0, 1, 2, 3]),
            sex_column_names(),
            false,
            ledger.clone(),
        );
        let present: Vec<usize> = std::iter::once(0).chain(4..n).collect();
        let pheno = phenotype_missing_except(
            "p_one_off",
            n,
            present.iter().copied(),
            present.iter().copied().filter(|i| i % 2 == 0),
        );
        let chroms: std::collections::HashSet<String> = ["chr1".to_string()].into_iter().collect();
        processor
            .fit_null_models(&[pheno], "pop1", None, Some(&chroms))
            .expect("precompute should succeed");

        assert!(processor.preflight_remediations_sorted().is_empty());
        let summary = ledger.drain_into_summary();
        assert!(
            summary
                .totals
                .failures_per_kind
                .contains_key("firth_null_model_precompute_failed"),
            "flag off must still fail Firth on a one-sample sex column: {summary:?}"
        );
    }

    #[test]
    fn preflight_enabled_skips_detect_only_pair_without_double_recording() {
        use crate::covariate_preflight::RemediationOutcome::SkippedDetectOnly;
        let n = 24;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_non_loco_processor(n, ramp_covariates(n), true, ledger.clone());
        // One case ⇒ fewer minority events than columns ⇒ InsufficientSamples: a detect-only
        // pathology no column drop can fix, so it is skipped, never remediated.
        let one_case = phenotype_with_cases("p_one_case", 0..1);
        let chroms: std::collections::HashSet<String> = ["chr1".to_string(), "chr2".to_string()]
            .into_iter()
            .collect();

        processor
            .fit_null_models(&[one_case], "pop1", None, Some(&chroms))
            .expect("precompute should succeed");

        let views = processor.preflight_remediation_views();
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].outcome, SkippedDetectOnly);
        assert!(views[0].dropped_covariates.is_empty());

        // The skipped pair never cached a null model.
        assert!(!processor.has_null_models_for_ancestry("pop1"));

        // Ledger: CovariatePreflightSkipped fanned across both planned
        // chromosomes, and NOT also StandardNullModelFitFailed.
        let summary = ledger.drain_into_summary();
        assert_eq!(
            summary
                .totals
                .failures_per_kind
                .get("covariate_preflight_skipped"),
            Some(&2),
            "one CovariatePreflightSkipped per planned chromosome"
        );
        assert!(
            !summary
                .totals
                .failures_per_kind
                .contains_key("standard_null_model_fit_failed"),
            "a preflight-skipped pair must not also be StandardNullModelFitFailed"
        );
    }

    /// pop2's only case has a non-finite covariate row, so the null model for
    /// pop2 would be fit on controls alone. The count has to follow that fit,
    /// not the raw case bitmap.
    #[test]
    fn degenerate_pairs_are_declined_on_the_samples_the_fit_would_use() {
        let n = 24;
        let mut covariates = ramp_covariates(n);
        covariates[[13, 1]] = f64::NAN;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_non_loco_processor(n, covariates, false, ledger.clone());
        let pop1 = Bitmap::from_range(0..12);
        let pop2 = Bitmap::from_range(12..24);
        let phenotypes = [
            phenotype_with_cases("p_ok", (0..n).filter(|i| i % 2 == 0)),
            phenotype_with_cases("p_pop1", [0, 2, 4, 13].into_iter()),
        ];
        let chroms = ["chr1".to_string(), "chr2".to_string()];

        let kept = processor.decline_degenerate_binary_phenotypes(
            &phenotypes,
            "pop1",
            Some(&pop1),
            &chroms,
        );
        assert_eq!(kept.len(), 2);
        assert!(!processor.is_pair_declined("pop1", "p_ok"));
        assert!(!processor.is_pair_declined("pop1", "p_pop1"));

        let kept = processor.decline_degenerate_binary_phenotypes(
            &phenotypes,
            "pop2",
            Some(&pop2),
            &chroms,
        );
        assert_eq!(
            kept.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(),
            ["p_ok"]
        );
        assert!(processor.is_pair_declined("pop2", "p_pop1"));
        assert!(!processor.is_pair_declined("pop2", "p_ok"));

        let summary = ledger.drain_into_summary();
        assert_eq!(
            summary
                .totals
                .failures_per_kind
                .get("degenerate_null_model"),
            Some(&2),
            "one record per planned chromosome"
        );
        assert!(summary.failures.iter().all(|record| {
            record.example_detail.as_deref()
                == Some(
                    "Degenerate null model: no cases among 11 analyzed samples \
                 (n_cases=0, n_controls=11)",
                )
        }));
    }

    #[test]
    fn preflight_disabled_is_a_no_op_and_pair_fails_normally() {
        let n = 24;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_non_loco_processor(n, ramp_covariates(n), false, ledger.clone());
        let separated = phenotype_with_cases("p_sep", n / 2..n);
        let chroms: std::collections::HashSet<String> = ["chr1".to_string()].into_iter().collect();

        processor
            .fit_null_models(&[separated], "pop1", None, Some(&chroms))
            .expect("precompute should succeed");

        // Flag off ⇒ preflight never ran: no remediations recorded.
        assert!(processor.preflight_remediations_sorted().is_empty());

        // The pair fell through to the standard fit, which refused the
        // separated design as unusable, and no preflight record was emitted.
        let summary = ledger.drain_into_summary();
        assert!(
            summary
                .totals
                .failures_per_kind
                .contains_key("degenerate_null_model"),
            "with the flag off the separated pair must still fail in precompute"
        );
        assert!(!summary
            .totals
            .failures_per_kind
            .contains_key("covariate_preflight_skipped"));
    }

    #[test]
    fn preflight_remediation_kind_is_order_independent() {
        use crate::covariate_preflight::PreflightFailureKind::{PerfectSeparation, RankDeficient};
        use crate::covariate_preflight::RemediationOutcome::{Remediated, Unrescuable};
        let processor = build_non_loco_processor(
            8,
            ramp_covariates(8),
            true,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
        );
        // Same (sample_set, phenotype) recorded with two kinds in OPPOSITE orders
        // across two pairs. "perfect_separation" < "rank_deficient", so the
        // deterministic collapse must keep PerfectSeparation for BOTH; the
        // outcome collapse keeps the most-actioned (Remediated < Unrescuable) and
        // the dropped columns are the union — all order-independent. A
        // last-writer-wins implementation would diverge between ssA and ssB.
        processor.record_preflight_remediation("ssA", "phe", RankDeficient, Unrescuable, vec![3]);
        processor.record_preflight_remediation(
            "ssA",
            "phe",
            PerfectSeparation,
            Remediated,
            vec![2],
        );
        processor.record_preflight_remediation(
            "ssB",
            "phe",
            PerfectSeparation,
            Remediated,
            vec![2],
        );
        processor.record_preflight_remediation("ssB", "phe", RankDeficient, Unrescuable, vec![3]);

        let got: std::collections::HashMap<(String, String), _> = processor
            .preflight_remediations_sorted()
            .into_iter()
            .collect();
        let a = &got[&("ssA".to_string(), "phe".to_string())];
        let b = &got[&("ssB".to_string(), "phe".to_string())];
        assert_eq!(a.kind, PerfectSeparation);
        assert_eq!(b.kind, PerfectSeparation);
        assert_eq!(a.outcome, Remediated);
        assert_eq!(b.outcome, Remediated);
        assert_eq!(a.dropped_columns, vec![2, 3]);
        assert_eq!(b.dropped_columns, vec![2, 3]);
    }

    // Guards a `debug_assert!`, which is compiled out under the release profile
    // (`CARGO_PROFILE: release` in the "Rust Release Tests" CI job). Skip there
    // rather than fail, since the expected panic can never fire without debug
    // assertions.
    #[test]
    #[cfg_attr(
        not(debug_assertions),
        ignore = "debug_assert! is a no-op in release builds"
    )]
    #[should_panic(expected = "covariate column-name map is missing")]
    fn preflight_views_debug_assert_catches_missing_column_names() {
        use crate::covariate_preflight::PreflightFailureKind::RankDeficient;
        use crate::covariate_preflight::RemediationOutcome::Remediated;
        // A processor built WITHOUT `with_covariate_column_names` — a mis-wired
        // harness. Recording a dropped column and then materializing the views
        // must trip the guard rather than silently emitting an empty
        // `dropped_covariates` for a "remediated" outcome.
        let master: Vec<String> = (0..8).map(|i| format!("s{i}")).collect();
        let config = VectorizedBatchConfig {
            covariate_preflight_auto_remediate: true,
            ..VectorizedBatchConfig::default()
        };
        let processor = VectorizedBatchProcessorBuilder::new(
            master,
            config,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(ramp_covariates(8), Bitmap::from_range(0..8))
        .build()
        .expect("processor construction should succeed");
        processor.record_preflight_remediation("pop1", "phe", RankDeficient, Remediated, vec![1]);

        let _ = processor.preflight_remediation_views();
    }

    /// Build a LOCO processor for `(pop1, pheno_id)` on the given chromosomes
    /// with zero offsets, the given covariate design + column names, and the
    /// preflight flag on.
    fn build_loco_processor(
        n: usize,
        pheno_id: &str,
        chroms: &[&str],
        covariates: Array2<f64>,
        ledger: Arc<crate::entities::GwasErrorRecorder>,
    ) -> VectorizedBatchProcessor {
        let master: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        let offsets: Vec<(&str, f64)> = master.iter().map(|s| (s.as_str(), 0.0)).collect();
        let repo = repo_with_pair("pop1", pheno_id, chroms, &offsets);
        let config = VectorizedBatchConfig {
            covariate_preflight_auto_remediate: true,
            ..VectorizedBatchConfig::default()
        };
        let mut column_names = vec!["intercept".to_string()];
        column_names.extend((1..covariates.ncols()).map(|j| format!("cov{j}")));
        VectorizedBatchProcessorBuilder::new(
            master,
            config,
            ledger,
            DatasetGenotypeCoding::STANDARD,
        )
        .with_loco_offset_repository(Arc::new(repo))
        .with_covariates(covariates, Bitmap::from_range(0..n as u32))
        .with_covariate_column_names(column_names)
        .build()
        .expect("processor construction should succeed")
    }

    /// Opens `chromosome`'s scope and fits `phenotypes` of `pop1` there, as
    /// the runner does at a boundary.
    fn fit_in_scope(
        processor: &VectorizedBatchProcessor,
        phenotypes: &[PhenotypeBitmap],
        chromosome: &str,
    ) {
        processor
            .fit_null_models(phenotypes, "pop1", None, None)
            .expect("planned");
        processor
            .open_chromosome_scope(chromosome, |_, _| true)
            .expect("the scope opens and fits");
    }

    /// chr1's LOCO offsets put every sample on its own label, the way an
    /// overfit Level 1 model does in a small cohort; chr2's are uninformative.
    /// Fits chr2, then chr1, whose scope stays open, and returns the ledger
    /// summary of both.
    fn precompute_overfit_chr1(
        preflight_on: bool,
    ) -> (
        VectorizedBatchProcessor,
        PhenotypeBitmap,
        crate::entities::GwasErrorSummary,
    ) {
        precompute_with_chr1_offsets(preflight_on, FeScoreRowMode::Off, |is_case| {
            Some(if is_case { 14.0 } else { -14.0 })
        })
    }

    /// `chr1_offset(is_case)` is a sample's chr1 LOCO offset, `None` when the
    /// sample has none. chr2's offsets are uninformative for every sample.
    fn precompute_with_chr1_offsets(
        preflight_on: bool,
        fe_score_row_mode: FeScoreRowMode,
        chr1_offset: impl Fn(bool) -> Option<f64>,
    ) -> (
        VectorizedBatchProcessor,
        PhenotypeBitmap,
        crate::entities::GwasErrorSummary,
    ) {
        let n = 200;
        let is_case = |i: usize| i % 10 == 0;
        let bt = phenotype_with_cases("bt", (0..n).filter(|&i| is_case(i)));
        let master: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        let overfit: HashMap<String, f64> = master
            .iter()
            .enumerate()
            .filter_map(|(i, id)| chr1_offset(is_case(i)).map(|offset| (id.clone(), offset)))
            .collect();
        let uninformative: HashMap<String, f64> =
            master.iter().map(|id| (id.clone(), 0.0)).collect();
        let mut repo = LocoOffsetRepository::new();
        repo.insert_for_test(
            "pop1".to_string(),
            "bt".to_string(),
            LocoOffsetData {
                chromosome_offsets: HashMap::from([
                    ("chr1".to_string(), overfit),
                    ("chr2".to_string(), uninformative),
                ]),
                sample_ids: master.clone(),
            },
            &master,
        );
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let mut config = VectorizedBatchConfig {
            covariate_preflight_auto_remediate: preflight_on,
            ..VectorizedBatchConfig::default()
        };
        config.fe_score_row_mode = fe_score_row_mode;
        let processor = VectorizedBatchProcessorBuilder::new(
            master,
            config,
            ledger.clone(),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_loco_offset_repository(Arc::new(repo))
        .with_covariates(ramp_covariates(n), Bitmap::from_range(0..n as u32))
        .with_covariate_column_names(vec!["intercept".to_string(), "cov1".to_string()])
        .build()
        .expect("processor construction should succeed");
        for chromosome in ["chr2", "chr1"] {
            fit_in_scope(&processor, std::slice::from_ref(&bt), chromosome);
        }
        let summary = ledger.drain_into_summary();
        (processor, bt, summary)
    }

    /// Only the chr1 null model is unusable, and Firth is never fit on it.
    #[test]
    fn a_degenerate_loco_fit_is_unusable_on_its_chromosome_only() {
        let (processor, bt, summary) = precompute_overfit_chr1(false);

        assert!(processor
            .unusable_null_model_reason("bt", "pop1", "chr1")
            .is_some());
        assert!(!processor.is_pair_declined("pop1", "bt"));
        for use_firth in [false, true] {
            assert!(processor
                .get_precomputed_null_model(&bt, "chr1", "pop1", use_firth)
                .is_err());
        }
        fit_in_scope(&processor, std::slice::from_ref(&bt), "chr2");
        assert!(processor
            .unusable_null_model_reason("bt", "pop1", "chr2")
            .is_none());
        for use_firth in [false, true] {
            assert!(processor
                .get_precomputed_null_model(&bt, "chr2", "pop1", use_firth)
                .is_ok());
        }
        assert_eq!(
            summary
                .totals
                .failures_per_kind
                .get("degenerate_null_model"),
            Some(&1)
        );
        assert_eq!(summary.totals.failures_per_kind.len(), 1, "{summary:?}");
        let detail = summary.failures[0].example_detail.as_deref().unwrap();
        assert!(
            detail.starts_with("Degenerate null model: information_ratio="),
            "{detail}"
        );
    }

    /// Dropping covariates cannot rescue a fit pinned by its offsets, so the
    /// covariate preflight neither skips it nor blames the covariates.
    #[test]
    fn covariate_preflight_leaves_an_offset_driven_degenerate_fit_to_the_fit() {
        let (processor, bt, summary) = precompute_overfit_chr1(true);
        assert_only_chr1_unusable(&processor, &bt, &summary);
    }

    /// chr1 is recorded unusable and degenerate, nothing else is recorded,
    /// and the covariate preflight took no action.
    fn assert_only_chr1_unusable(
        processor: &VectorizedBatchProcessor,
        bt: &PhenotypeBitmap,
        summary: &crate::entities::GwasErrorSummary,
    ) {
        assert!(processor
            .unusable_null_model_reason("bt", "pop1", "chr1")
            .is_some());
        assert!(!processor.is_pair_declined("pop1", "bt"));
        assert_eq!(
            summary
                .totals
                .failures_per_kind
                .get("degenerate_null_model"),
            Some(&1),
            "{summary:?}"
        );
        assert_eq!(summary.totals.failures_per_kind.len(), 1, "{summary:?}");
        assert!(processor.preflight_remediations_sorted().is_empty());
        fit_in_scope(processor, std::slice::from_ref(bt), "chr2");
        assert!(processor
            .unusable_null_model_reason("bt", "pop1", "chr2")
            .is_none());
    }

    /// Offsets of every magnitude that pin every label are degenerate with the
    /// preflight on or off, whether IRLS converges, collapses, or stops early.
    #[test]
    fn offset_driven_collapse_is_degenerate_at_every_magnitude_with_or_without_preflight() {
        for preflight_on in [false, true] {
            for magnitude in [14.0, 22.0, 30.0] {
                let (processor, bt, summary) =
                    precompute_with_chr1_offsets(preflight_on, FeScoreRowMode::Off, |is_case| {
                        Some(if is_case { magnitude } else { -magnitude })
                    });
                assert_only_chr1_unusable(&processor, &bt, &summary);
            }
        }
    }

    /// Under LOCO the unusable record lives in its chromosome's scope, and
    /// block setup reads it there: chr1 goes Fisher only and is tagged, chr2
    /// is score-tested, and a declined pair is skipped.
    #[test]
    fn block_setup_routes_each_loco_chromosome_by_its_own_fit() {
        use crate::entities::GwasErrorKind;
        let (processor, bt, _) =
            precompute_with_chr1_offsets(false, FeScoreRowMode::Always, |is_case| {
                Some(if is_case { 14.0 } else { -14.0 })
            });
        let route = |chromosome| {
            fit_in_scope(&processor, std::slice::from_ref(&bt), chromosome);
            super::super::score_path::resolve_logistic_fit(&processor, &bt, "pop1", chromosome)
                .expect("routing does not fail")
        };

        assert_eq!(
            route("chr1").fisher_only_kind(),
            Some(GwasErrorKind::FisherFallbackDegenerateNullModel)
        );
        assert!(route("chr2").is_score());

        processor.decline_pair("pop1", "bt");
        assert!(matches!(
            route("chr2"),
            super::super::score_path::PhenotypeBundleResolution::Skipped
        ));
    }

    /// Without the `Always` companion an unusable fit gets no Fisher-only
    /// rows: block setup skips the triplet.
    #[test]
    fn an_unusable_fit_is_skipped_without_the_always_companion() {
        let (processor, bt, _) =
            precompute_with_chr1_offsets(false, FeScoreRowMode::Off, |is_case| {
                Some(if is_case { 14.0 } else { -14.0 })
            });
        let route = |chromosome| {
            fit_in_scope(&processor, std::slice::from_ref(&bt), chromosome);
            super::super::score_path::resolve_logistic_fit(&processor, &bt, "pop1", chromosome)
                .expect("routing does not fail")
        };

        assert!(processor
            .unusable_null_model_reason("bt", "pop1", "chr1")
            .is_some());
        assert!(matches!(
            route("chr1"),
            super::super::score_path::PhenotypeBundleResolution::Skipped
        ));
        assert!(route("chr2").is_score());
    }

    #[test]
    fn a_declined_null_model_route_skips_the_triplet_under_always() {
        let (mut processor, bt, _) =
            precompute_with_chr1_offsets(false, FeScoreRowMode::Always, |is_case| {
                Some(if is_case { 14.0 } else { -14.0 })
            });
        processor.decline_every_fisher_opportunity_for_test();

        assert!(matches!(
            super::super::score_path::resolve_logistic_fit(&processor, &bt, "pop1", "chr1")
                .expect("routing does not fail"),
            super::super::score_path::PhenotypeBundleResolution::Skipped
        ));
    }

    /// A cohort with no fit-eligible samples is not a degenerate response; its
    /// own failure names it, so nothing is declined or recorded here.
    #[test]
    fn an_empty_cohort_is_not_declined_as_degenerate() {
        let n = 24;
        let mut covariates = ramp_covariates(n);
        for i in 12..n {
            covariates[[i, 1]] = f64::NAN;
        }
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_non_loco_processor(n, covariates, false, ledger.clone());
        let phenotypes = [phenotype_with_cases("bt", (0..n).filter(|i| i % 2 == 0))];

        let kept = processor.decline_degenerate_binary_phenotypes(
            &phenotypes,
            "pop2",
            Some(&Bitmap::from_range(12..24)),
            &["chr1".to_string()],
        );

        assert_eq!(kept.len(), 1);
        assert!(!processor.is_pair_declined("pop2", "bt"));
        assert!(ledger.drain_into_summary().failures.is_empty());
    }

    /// Only chr1's controls have offsets, so LOCO trimming leaves a constant
    /// response the pre-fit count could not see. It is degenerate, not a
    /// covariate problem, with the preflight on or off.
    #[test]
    fn a_response_made_constant_by_loco_trimming_is_degenerate() {
        for preflight_on in [false, true] {
            let (processor, bt, summary) =
                precompute_with_chr1_offsets(preflight_on, FeScoreRowMode::Off, |is_case| {
                    (!is_case).then_some(0.0)
                });
            assert_only_chr1_unusable(&processor, &bt, &summary);
        }
    }

    #[test]
    fn preflight_enabled_skips_detect_only_pair_in_loco_mode() {
        let n = 24;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_loco_processor(
            n,
            "p_one_case",
            &["chr1"],
            ramp_covariates(n),
            ledger.clone(),
        );
        // One case ⇒ InsufficientSamples ⇒ detect-only skip under LOCO too.
        let one_case = phenotype_with_cases("p_one_case", 0..1);

        fit_in_scope(&processor, &[one_case], "chr1");

        // Recorded once for the metadata block; no null model cached.
        assert_eq!(processor.preflight_remediations_sorted().len(), 1);
        assert!(!processor.has_null_models_for_ancestry("pop1"));

        // LOCO records one CovariatePreflightSkipped per (pop, pheno, chr)
        // triplet — and never StandardNullModelFitFailed for the skipped pair.
        let summary = ledger.drain_into_summary();
        assert_eq!(
            summary
                .totals
                .failures_per_kind
                .get("covariate_preflight_skipped"),
            Some(&1),
            "one CovariatePreflightSkipped per LOCO triplet"
        );
        assert!(!summary
            .totals
            .failures_per_kind
            .contains_key("standard_null_model_fit_failed"));
    }

    #[test]
    fn preflight_enabled_remediates_rank_deficient_pair_in_loco_mode() {
        use crate::covariate_preflight::RemediationOutcome::Remediated;
        let n = 24;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor =
            build_loco_processor(n, "p_dup", &["chr1"], dup_covariates(n), ledger.clone());
        let pheno = phenotype_with_cases("p_dup", (0..n).filter(|i| i % 2 == 0));

        fit_in_scope(&processor, &[pheno], "chr1");

        // Remediated under LOCO: reduced design fit and cached; metadata records
        // the dropped duplicate; no skip and no fit-failure in the ledger.
        assert!(processor.has_null_models_for_ancestry("pop1"));
        let views = processor.preflight_remediation_views();
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].outcome, Remediated);
        assert_eq!(views[0].dropped_covariates, vec!["cov2".to_string()]);
        let summary = ledger.drain_into_summary();
        assert!(!summary
            .totals
            .failures_per_kind
            .contains_key("covariate_preflight_skipped"));
        assert!(!summary
            .totals
            .failures_per_kind
            .contains_key("standard_null_model_fit_failed"));
    }

    #[test]
    fn remediated_null_fit_matches_manual_predrop() {
        // Golden equivalence: remediating a rank-deficient design (drop the
        // duplicate column, then fit) must yield the SAME null fit as fitting a
        // design where the duplicate was never present. Since the per-variant
        // score statistic is a pure function of (covariate rows, weights, inv_xt_w_x)
        // — all taken from this fit — an identical fit guarantees identical
        // p-values, which is the whole contract of design-only remediation.
        use crate::entities::NullModel;
        let n = 24;
        let pheno = phenotype_with_cases("p", (0..n).filter(|i| i % 2 == 0));
        let chroms: std::collections::HashSet<String> = ["chr1".to_string()].into_iter().collect();

        // A: rank-deficient [intercept, ramp, ramp], flag ON ⇒ drops col2.
        let proc_a = build_non_loco_processor(
            n,
            dup_covariates(n),
            true,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
        );
        proc_a
            .fit_null_models(std::slice::from_ref(&pheno), "pop1", None, Some(&chroms))
            .expect("A precompute");

        // B: the manually pre-dropped [intercept, ramp], flag OFF.
        let proc_b = build_non_loco_processor(
            n,
            ramp_covariates(n),
            false,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
        );
        proc_b
            .fit_null_models(std::slice::from_ref(&pheno), "pop1", None, Some(&chroms))
            .expect("B precompute");

        let a = proc_a
            .get_precomputed_null_model(&pheno, "chr1", "pop1", false)
            .expect("A cached a remediated fit");
        let b = proc_b
            .get_precomputed_null_model(&pheno, "chr1", "pop1", false)
            .expect("B cached a fit");

        let (NullModel::Logistic(fa), NullModel::Logistic(fb)) = (&*a, &*b) else {
            panic!("both must be logistic null fits");
        };

        // A recorded which columns it kept; B is the identity (full) design.
        assert_eq!(fa.kept_columns, Some(vec![0, 1]));
        assert_eq!(fb.kept_columns, None);

        // Both fits span the same 2-column design, so every fit quantity matches.
        assert_eq!(fa.inv_xt_w_x.shape(), &[2, 2]);
        assert_eq!(fb.inv_xt_w_x.shape(), &[2, 2]);
        for (x, y) in fa.inv_xt_w_x.iter().zip(fb.inv_xt_w_x.iter()) {
            assert!((x - y).abs() < 1e-12, "inv_xt_w_x mismatch: {x} vs {y}");
        }
        for (x, y) in fa.weights.iter().zip(fb.weights.iter()) {
            assert!((x - y).abs() < 1e-12, "weights mismatch");
        }
        for (x, y) in fa.residuals.iter().zip(fb.residuals.iter()) {
            assert!((x - y).abs() < 1e-12, "residuals mismatch");
        }
    }

    /// Intercept (col 0) + `blocks` orthogonal columns, each perfectly separating
    /// its own block of rows (±1 by case/control, 0 elsewhere). Full rank, so the
    /// rank step drops nothing; de-separating needs every block dropped, so with
    /// more blocks than the drop budget the design is unrescuable.
    fn separating_block_covariates(blocks: usize, rows_per_block: usize) -> Array2<f64> {
        let n = blocks * rows_per_block;
        let mut x = Array2::<f64>::zeros((n, blocks + 1));
        for i in 0..n {
            x[[i, 0]] = 1.0;
            let is_case = (i % rows_per_block) < 2;
            x[[i, i / rows_per_block + 1]] = if is_case { 1.0 } else { -1.0 };
        }
        x
    }

    #[test]
    fn preflight_unrescuable_separation_skips_without_double_recording() {
        use crate::covariate_preflight::RemediationOutcome::Unrescuable;
        // 10 separating columns > SEP_DROP_HARD_CAP (8): remediation drops to the
        // budget and still cannot clear separation -> unrescuable -> skipped.
        let (blocks, rpb) = (10usize, 4usize);
        let n = blocks * rpb;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_non_loco_processor(
            n,
            separating_block_covariates(blocks, rpb),
            true,
            ledger.clone(),
        );
        let pheno = phenotype_with_cases("p_sep", (0..n).filter(|i| i % rpb < 2));
        let chroms: std::collections::HashSet<String> = ["chr1".to_string(), "chr2".to_string()]
            .into_iter()
            .collect();

        processor
            .fit_null_models(&[pheno], "pop1", None, Some(&chroms))
            .expect("precompute should succeed");

        let views = processor.preflight_remediation_views();
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].outcome, Unrescuable);
        assert!(views[0].dropped_covariates.is_empty());
        // Unrescuable => skipped, never fit, so no null model and no fit-failure.
        assert!(!processor.has_null_models_for_ancestry("pop1"));
        let summary = ledger.drain_into_summary();
        assert_eq!(
            summary
                .totals
                .failures_per_kind
                .get("covariate_preflight_skipped"),
            Some(&2),
            "one CovariatePreflightSkipped per planned chromosome"
        );
        assert!(!summary
            .totals
            .failures_per_kind
            .contains_key("standard_null_model_fit_failed"));
    }

    #[test]
    fn preflight_mixed_phenotypes_get_independent_dispositions() {
        use crate::covariate_preflight::RemediationOutcome::{Remediated, SkippedDetectOnly};
        // One rank-deficient design shared by two phenotypes that must receive
        // INDEPENDENT dispositions in a single precompute (per-pair keying):
        //  - alternating cases  -> remediable      -> drop the duplicate, fit.
        //  - one case           -> InsufficientSamples (detect-only) -> skip.
        let n = 24;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = build_non_loco_processor(n, dup_covariates(n), true, ledger.clone());
        let remediable = phenotype_with_cases("p_dup", (0..n).filter(|i| i % 2 == 0));
        let detect_only = phenotype_with_cases("p_one_case", 0..1);
        let chroms: std::collections::HashSet<String> = ["chr1".to_string(), "chr2".to_string()]
            .into_iter()
            .collect();

        processor
            .fit_null_models(&[remediable, detect_only], "pop1", None, Some(&chroms))
            .expect("precompute should succeed");

        let views = processor.preflight_remediation_views();
        assert_eq!(views.len(), 2);
        let by: std::collections::HashMap<&str, _> =
            views.iter().map(|v| (v.phenotype_id.as_str(), v)).collect();
        assert_eq!(by["p_dup"].outcome, Remediated);
        assert_eq!(by["p_dup"].dropped_covariates, vec!["cov2".to_string()]);
        assert_eq!(by["p_one_case"].outcome, SkippedDetectOnly);
        assert!(by["p_one_case"].dropped_covariates.is_empty());

        // Only the detect-only pair is a skip (fanned across both chromosomes);
        // the remediated pair produced a model and is NOT a skip or a fit failure.
        let summary = ledger.drain_into_summary();
        assert_eq!(
            summary
                .totals
                .failures_per_kind
                .get("covariate_preflight_skipped"),
            Some(&2),
            "exactly the detect-only pair, fanned across two chromosomes"
        );
        assert!(!summary
            .totals
            .failures_per_kind
            .contains_key("standard_null_model_fit_failed"));
    }

    fn config_without_firth() -> VectorizedBatchConfig {
        VectorizedBatchConfig {
            enable_firth_fallback: false,
            ..VectorizedBatchConfig::default()
        }
    }

    /// A present finite offset is kept, including 0.0. An absent master index
    /// and a present NaN are dropped. The returned offsets stay in master order.
    #[test]
    fn get_valid_samples_keeps_finite_offsets_and_drops_absent_and_nan() {
        let master = vec![
            "finite".to_string(),
            "absent".to_string(),
            "nan".to_string(),
            "zero".to_string(),
        ];
        let mut repo = LocoOffsetRepository::new();
        repo.insert_for_test(
            "pop1".to_string(),
            "p1".to_string(),
            LocoOffsetData {
                chromosome_offsets: HashMap::from([(
                    "chr1".to_string(),
                    HashMap::from([
                        ("finite".to_string(), 1.5),
                        ("nan".to_string(), f64::NAN),
                        ("zero".to_string(), 0.0),
                    ]),
                )]),
                sample_ids: master.clone(),
            },
            &master,
        );
        let processor = VectorizedBatchProcessorBuilder::new(
            master,
            config_without_firth(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_loco_offset_repository(Arc::new(repo))
        .build()
        .expect("processor construction should succeed");
        let phenotype = empty_phenotype_bitmap("p1");
        processor
            .fit_null_models(std::slice::from_ref(&phenotype), "pop1", None, None)
            .expect("planned, so the scope reads p1");
        processor
            .open_chromosome_scope("chr1", |_, _| true)
            .expect("chr1 offsets");

        let (indices, offsets) =
            super::get_valid_samples_for_null_model(&processor, &phenotype, "chr1", "pop1", None)
                .expect("present finite offsets must not fail the fit");

        assert_eq!(indices, vec![0, 3]);
        let offsets = offsets.expect("LOCO path returns the finite offsets");
        assert_eq!(offsets.len(), 2);
        assert!((offsets[0] - 1.5).abs() < 1e-12);
        assert_eq!(offsets[1], 0.0);
    }

    /// A singleton sex level is full rank, so the older duplicate-column golden
    /// test does not cover it. Flag-on remediation of that column must produce
    /// the same variant score row as a design that never contained the column.
    /// A ledger-only assertion would stay green if the drop were recorded and
    /// the column were still fit.
    #[test]
    fn low_contrast_score_row_matches_manual_covariate_removal() {
        use empiroar_core::genetic_utils::ETXRoaringGenotype;
        use empiroar_identity::sample_utils::SampleFilterBuilder;

        let n = 120;
        // Sample 0 is the only sex=1 row that the phenotype keeps. The case
        // pattern overlaps the ramp without separating it. Every contingency
        // cell must clear the score-test threshold of 25: Fisher ignores
        // covariates, so a Fisher row would match either design.
        let present: Vec<usize> = std::iter::once(0).chain(2..n).collect();
        let cases = present.iter().copied().filter(|i| i % 2 == 0);
        let pheno = phenotype_missing_except("p_one", n, present.iter().copied(), cases);
        let chroms: std::collections::HashSet<String> = ["chr1".to_string()].into_iter().collect();

        let proc_on = build_named_non_loco_processor(
            n,
            sex_and_ramp(n, &[0, 1]),
            sex_column_names(),
            true,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
        );
        proc_on
            .fit_null_models(std::slice::from_ref(&pheno), "pop1", None, Some(&chroms))
            .expect("flag-on precompute");

        // Intercept and the ramp only: the column the screen should have dropped.
        let mut reduced = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            reduced[[i, 0]] = 1.0;
            reduced[[i, 1]] = i as f64;
        }
        let proc_manual = build_named_non_loco_processor(
            n,
            reduced,
            vec!["intercept".to_string(), "cov2".to_string()],
            false,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
        );
        proc_manual
            .fit_null_models(std::slice::from_ref(&pheno), "pop1", None, Some(&chroms))
            .expect("manual precompute");

        // About half the samples carry the alternate allele, including the
        // singleton sex sample. A rare genotype falls through to Fisher.
        let mut variant = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        for i in (0..n).step_by(2) {
            variant.hets.add(i as u32);
        }
        for i in (1..n).step_by(4) {
            variant.encoded_homs.add(i as u32);
        }
        let filter = SampleFilterBuilder::from_sample_count(n as u32);
        let selection = super::super::variant_selection::VariantSelection::all(1);

        let rows_on = proc_on
            .process_binary_with_ancestry_null_model(
                std::slice::from_ref(&variant),
                selection,
                std::slice::from_ref(&pheno),
                &filter,
                "pop1",
            )
            .expect("flag-on score");
        let rows_manual = proc_manual
            .process_binary_with_ancestry_null_model(
                std::slice::from_ref(&variant),
                selection,
                std::slice::from_ref(&pheno),
                &filter,
                "pop1",
            )
            .expect("manual score");
        assert_eq!(rows_on.len(), 1, "flag-on must emit the variant row");
        assert_eq!(
            rows_manual.len(),
            1,
            "manual removal must emit the variant row"
        );

        let on = &rows_on[0];
        let manual = &rows_manual[0];
        assert_eq!(
            on.regression_type,
            crate::entities::RegressionType::ScoreTest,
            "the row must be a score test, which uses the covariate design; got {on:?}"
        );
        assert_eq!(on.regression_type, manual.regression_type);
        let on_beta = on
            .score_beta
            .unwrap_or_else(|| panic!("flag-on score beta missing: {on:?}"));
        let manual_beta = manual.score_beta.expect("manual score beta");
        assert!(
            (f64::from(on_beta) - f64::from(manual_beta)).abs() < 1e-12,
            "score beta {on_beta} != manual removal {manual_beta}"
        );
        assert!(
            (on.p_value - manual.p_value).abs() < 1e-8,
            "p-value {} != manual removal {}",
            on.p_value,
            manual.p_value
        );
        assert!(
            on.score_beta.unwrap().abs() > 1e-4,
            "a near-zero beta matches either design; the genotype must move the score"
        );

        // The column the screen claims to drop must be absent from the cached
        // design, and the manual arm must be the identity of that reduced design.
        let on_fit = proc_on
            .get_precomputed_null_model(&pheno, "chr1", "pop1", false)
            .expect("flag-on null");
        let manual_fit = proc_manual
            .get_precomputed_null_model(&pheno, "chr1", "pop1", false)
            .expect("manual null");
        let (
            crate::entities::NullModel::Logistic(on_null),
            crate::entities::NullModel::Logistic(manual_null),
        ) = (&*on_fit, &*manual_fit)
        else {
            panic!("both arms cache a logistic null");
        };
        assert_eq!(on_null.kept_columns.as_deref(), Some(&[0, 2][..]));
        assert!(manual_null.kept_columns.is_none());
    }
}
