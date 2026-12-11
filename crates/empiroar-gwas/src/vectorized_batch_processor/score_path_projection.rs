use super::*;

pub(crate) fn precompute_projection_matrices_from_pair(
    processor: &VectorizedBatchProcessor,
    pair: &VariantPhenotypePair,
    null_fit: &LogisticNullFit,
    sample_indices: &[usize],
    dense_indices: &[usize],
    sample_set_id: &str,
    cohort: PhenotypeEligibleCohort,
    phenotype: &PhenotypeBitmap,
    firth: Result<super::firth_path::FirthNull, super::firth_path::FirthNullError>,
) -> Result<PrecomputedProjection, String> {
    let master_n_samples = processor.master_sample_ids().len() as u32;
    let n_samples = sample_indices.len();
    // A null fit on a reduced design keeps `kept_columns`; its design is a
    // gathered copy of those columns, so `n_covars` matches the reduced
    // `inv_xt_w_x` for the score and Firth paths alike.
    let design = processor.projection_designs.get_or_insert(
        sample_set_id,
        processor.covariates_or_intercept(),
        null_fit.kept_columns.as_deref(),
        sample_indices,
    );
    debug!(
        "PRECOMPUTING projection matrices: {} samples × {} covariates for phenotype {} ancestry {}",
        n_samples,
        design.n_covars(),
        pair.phenotype_id,
        sample_set_id
    );
    debug_assert_eq!(
        design.n_covars(),
        null_fit.inv_xt_w_x.nrows(),
        "projection covariate columns must match the (possibly reduced) null fit inv_xt_w_x"
    );

    let mut weights_filtered = Array1::<f64>::zeros(n_samples);
    let mut residuals_filtered = Array1::<f64>::zeros(n_samples);
    for (i, &dense_idx) in dense_indices.iter().enumerate() {
        weights_filtered[i] = null_fit.weights[dense_idx];
        residuals_filtered[i] = null_fit.residuals[dense_idx];
    }
    // Without covariates the score path takes its intercept-only branch,
    // which reads no `xtr`.
    let xtr = match processor.covariate_matrix {
        Some(_) => design.matrix().t().dot(&residuals_filtered),
        None => Array1::<f64>::zeros(1),
    };

    let mut projection_samples_bitmap = Bitmap::new();
    for &idx in sample_indices {
        projection_samples_bitmap.add(idx as u32);
    }
    // Gate score-test regression on samples with usable weight (w > 1e-10),
    // not on the entire projection bitmap. Cloning proj_bitmap here would keep
    // zero-weight samples in the regression set, which biases the score statistic
    // on cancellation-heavy variants.
    let nonzero_weight_mask =
        build_nonzero_weight_mask(sample_indices, weights_filtered.as_slice());
    let gate_is_full = cohort.nonzero_weight_gate_is_full(&nonzero_weight_mask);

    Ok(PrecomputedProjection {
        design,
        residuals: residuals_filtered,
        weights: weights_filtered,
        inv_xtwx: null_fit.inv_xt_w_x.clone(),
        xtr,
        n_samples,
        projection_samples_bitmap,
        nonzero_weight_mask,
        gate_is_full,
        cohort,
        phenotype_cases: phenotype.cases.clone(),
        harmonization_coding: processor.harmonization_coding(master_n_samples),
        firth,
    })
}

/// Numerical floor below which a null-fit weight is treated as zero for the
/// purpose of gating the score-test regression sample set.
///
/// Samples with `|w| <= MIN_USABLE_WEIGHT` contribute negligibly to the
/// information matrix and are excluded so that their cancellation in the
/// score numerator and denominator does not bias the test statistic. This
/// constant is the single source of truth for the threshold used by both
/// the per-pair and block-mode projection paths; updating it here updates
/// all gates uniformly.
pub(crate) const MIN_USABLE_WEIGHT: f64 = 1e-10;

/// True when a null-fit weight is large enough to participate in the
/// score-test regression. Wrapping the gate in a tiny inline helper keeps
/// the definition centralised and easy to assert against in tests.
#[inline]
pub(crate) fn is_usable_weight(w: f64) -> bool {
    w.abs() > MIN_USABLE_WEIGHT
}

/// Build the usable-weight bitmap: only samples whose null-fit
/// weight is above the canonical numerical floor enter the score-test
/// regression set. The block-mode constructor already does this directly;
/// this helper lets the per-pair constructor stay aligned with one
/// canonical definition.
#[inline]
pub(crate) fn build_nonzero_weight_mask(
    sample_indices: &[usize],
    weights: Option<&[f64]>,
) -> Bitmap {
    let mut mask = Bitmap::new();
    match weights {
        Some(w) => {
            for (local_idx, &master_idx) in sample_indices.iter().enumerate() {
                if local_idx < w.len() && is_usable_weight(w[local_idx]) {
                    mask.add(master_idx as u32);
                }
            }
        }
        None => {
            for &master_idx in sample_indices {
                mask.add(master_idx as u32);
            }
        }
    }
    mask
}

/// Per-(phenotype, sample_set, chromosome) hot-loop bundle. Replaces the
/// three parallel `HashMap<String, _>` maps (projection, null model, Firth
/// offsets) the variant-major path maintains, so the per-pair body
/// reads its inputs through one array index instead of three concurrent
/// lookups.
///
/// Every cached value is held by `Arc`, so building the bundle is a refcount
/// bump per phenotype. The projection is built from the null-model cache and
/// then stands alone, its Firth null state included.
/// The bundle is the view the score-path scheduler reads from.
pub(crate) struct PhenotypeProjectionBundle<'a> {
    pub(crate) phenotype: &'a PhenotypeBitmap,
    pub(crate) projection: Arc<PrecomputedProjection>,
    /// Per-triplet Firth outcome: read the Firth null state off
    /// `projection`, the reason the Firth null fit failed, or `Disabled`
    /// when Firth fallback is off. Read once per row inside the
    /// firth-threshold gate.
    pub(crate) firth_state: crate::vectorized_batch_processor::FirthBlockState,
}

/// Per-(phenotype, sample_set, chromosome) bundle consumed by the
/// phenotype-major scheduler. `Score` wraps the regression bundle that
/// drives the score / Firth / Fisher-fallback chain. `FisherOnly` is
/// produced only when the standard null fit is unavailable AND
/// the Fisher policy emits for a missing null model: the per-row code emits a Fisher row
/// tagged with its [`FisherOnlyCause`] and never touches a projection. The
/// two arms share the same planner (`PhenotypeMajorTask` indexes a
/// `PhenotypeBundle`) and the same `score_task` driver, so the scheduler
/// stays bundle-kind agnostic and cache locality for `Score` bundles is
/// unchanged.
pub(crate) enum PhenotypeBundle<'a> {
    Score(PhenotypeProjectionBundle<'a>),
    /// Standard null fit unavailable AND the Fisher policy emits for it.
    /// The cohort is built once at block setup with `loco_present = None`
    /// since no null-fit-derived presence mask exists; the per-row body
    /// reuses this cohort for every variant in the chunk.
    FisherOnly {
        phenotype: &'a PhenotypeBitmap,
        cohort: PhenotypeEligibleCohort,
        cause: FisherOnlyCause,
        harmonization_coding: HarmonizationCoding,
    },
}

impl PhenotypeBundle<'_> {
    pub(crate) fn phenotype_id(&self) -> &str {
        match self {
            PhenotypeBundle::Score(bundle) => bundle.phenotype.id.as_str(),
            PhenotypeBundle::FisherOnly { phenotype, .. } => phenotype.id.as_str(),
        }
    }

    /// Samples the planner counts carriers against for a one-phenotype block.
    /// `Score` uses the projection sample bitmap, which is the set before the
    /// nonzero-weight gate. `FisherOnly` uses the eligible-cohort mask.
    /// Neither rebuilds the cohort. A block with two or more phenotypes does
    /// not call this; it shares the coarser block mask.
    pub(crate) fn planner_cohort_mask(&self) -> &croaring::Bitmap {
        match self {
            PhenotypeBundle::Score(bundle) => &bundle.projection.projection_samples_bitmap,
            PhenotypeBundle::FisherOnly { cohort, .. } => cohort.mask(),
        }
    }
}

/// Why a phenotype's block is Fisher-only: the kind every row is tagged with
/// and its detail. Both kinds null the headline, so the rows carry
/// `fe_p_value` from `--always-fisher-exact` without being ranked as
/// associations.
#[derive(Clone)]
pub(crate) struct FisherOnlyCause {
    pub(crate) kind: GwasErrorKind,
    pub(crate) detail: Arc<str>,
    pub(crate) route: crate::entities::FisherRoute,
}

/// Per-task reusable roaring bitmaps for the four gating ANDs that every
/// `(variant, phenotype)` pair performs in [`score_one_pair`]. One scratch
/// per phenotype-major chunk; rebound via `clone_from` + `and_inplace` /
/// `andnot_inplace` for each variant so steady-state allocations are zero.
pub(crate) type PairScratch = crate::vectorized_batch_processor::shared::PairBitmapScratch;

/// Borrowed view over the four bitmaps every binary test inspects for a
/// single `(variant, phenotype)` pair. Built from a `PairScratch` so the
/// underlying roaring containers reuse their allocations across all
/// variants in a phenotype-major chunk; the value object exists so the
/// composer in `score_one_pair` reads `pair_sets.valid_raw` etc. as
/// named fields instead of touching the scratch's raw bitmaps directly.
pub(crate) struct PairValidSets<'s> {
    /// Cohort-valid non-missing samples (`valid_raw`).
    #[allow(dead_code)]
    pub(crate) valid_raw: &'s Bitmap,
    /// Carrier side of the contingency table (`valid_raw ∩ cases`),
    /// where `valid_raw` = cohort ∩ {samples without missing genotype}.
    #[allow(dead_code)]
    pub(crate) valid_cases: &'s Bitmap,
    /// Non-carrier side of the contingency table (`valid_raw ∖ cases`).
    #[allow(dead_code)]
    pub(crate) valid_controls: &'s Bitmap,
    /// Regression-internal sample set
    /// (`valid_raw ∩ nonzero_weight_mask`); strictly a subset of
    /// `valid_raw`. Retained for cohort-bitmap parity assertions.
    #[allow(dead_code)]
    pub(crate) valid_samples: &'s Bitmap,
    /// Cardinality of the pre-weight-gate cohort intersection
    /// (`valid_raw`). This is the emitted table's `n` and the universe of
    /// its allele cells. `valid_samples` is the regression set and is not
    /// that universe.
    #[allow(dead_code)]
    pub(crate) n_valid_raw: u32,
    /// Cardinality of `valid_samples`, used by the test route.
    pub(crate) n_valid_samples: u32,
}

impl<'s> PairValidSets<'s> {
    #[inline]
    pub(crate) fn from_scratch(
        scratch: &'s PairScratch,
        n_valid_raw: u32,
        n_valid_samples: u32,
    ) -> Self {
        PairValidSets {
            valid_raw: &scratch.valid_raw,
            valid_cases: &scratch.valid_cases,
            valid_controls: &scratch.valid_controls,
            valid_samples: &scratch.valid_samples,
            n_valid_raw,
            n_valid_samples,
        }
    }

    /// Populate pair bitmap scratch; used by unit tests that assert cohort
    /// bitmap semantics without building a harmonized contingency table.
    #[cfg(test)]
    pub(crate) fn build(
        cohort: &PhenotypeEligibleCohort,
        cases: &Bitmap,
        nonzero_weight_mask: &Bitmap,
        gate_is_full: bool,
        variant: &ETXRoaringGenotype,
        scratch: &'s mut PairScratch,
    ) -> Option<Self> {
        let outcome = cohort.build_pair_bitmaps_into(
            &mut scratch.valid_raw,
            &mut scratch.valid_cases,
            &mut scratch.valid_controls,
            &mut scratch.valid_samples,
            variant,
            cases,
            nonzero_weight_mask,
            gate_is_full,
        );
        match outcome {
            crate::eligible_cohort::PairBitmapsBuildOutcome::Built {
                n_valid_raw,
                n_valid_samples,
            } => Some(Self::from_scratch(scratch, n_valid_raw, n_valid_samples)),
            crate::eligible_cohort::PairBitmapsBuildOutcome::EmptyCohort
            | crate::eligible_cohort::PairBitmapsBuildOutcome::EmptyAfterGate => None,
        }
    }
}

/// Outcome of resolving the logistic null model for one phenotype.
/// `Score` carries a validated `Arc<NullModel>` (variant proven Logistic)
/// for the score-path bundle. `FisherOnly` is emitted when the null fit
/// is missing AND the Fisher policy emits for it: the caller builds a
/// Fisher-only bundle so every kept variant still produces a result row
/// tagged with the cause. `Skipped` is the fallthrough when the policy
/// declines; the failure was already recorded, so the phenotype drops out of
/// the block silently.
pub(crate) enum PhenotypeBundleResolution {
    Score(Arc<NullModel>),
    FisherOnly(FisherOnlyCause),
    Skipped,
}

#[cfg(test)]
impl PhenotypeBundleResolution {
    /// The tag a Fisher-only route stamps on its rows; `None` otherwise.
    pub(crate) fn fisher_only_kind(&self) -> Option<GwasErrorKind> {
        match self {
            Self::FisherOnly(cause) => Some(cause.kind),
            Self::Score(_) | Self::Skipped => None,
        }
    }

    pub(crate) fn is_score(&self) -> bool {
        matches!(self, Self::Score(_))
    }
}

/// The bundle for a triplet without a usable null model. The cause's detail
/// is built only when the policy emits.
#[inline]
fn fisher_only_or_skip(
    decision: FisherDecision,
    kind: GwasErrorKind,
    detail: impl FnOnce() -> Arc<str>,
) -> PhenotypeBundleResolution {
    match decision {
        FisherDecision::Emit { route, .. } => {
            PhenotypeBundleResolution::FisherOnly(FisherOnlyCause {
                kind,
                detail: detail(),
                route,
            })
        }
        FisherDecision::Decline => PhenotypeBundleResolution::Skipped,
    }
}

/// Resolve the cached logistic null model for `phenotype`: the one place block
/// setup decides whether a phenotype is scored, Fisher only, or skipped.
///
/// A declined pair (LOCO coverage missing, or no cases or no controls) was
/// recorded when it was declined and is skipped silently.
/// A fit the precompute found unusable was recorded there once, so it is
/// routed without another record: Fisher-only rows tagged
/// `FisherFallbackDegenerateNullModel` when the Fisher policy emits for a
/// missing null model, skipped otherwise.
/// Any other missing fit is recorded as `MissingPrecomputedNullModel` and,
/// when the policy emits, gets Fisher-only rows tagged
/// `FisherFallbackNoNullModelAvailable`. Firth-only fits are a programmer
/// invariant violation and bubble up as `Err` so the block aborts.
pub(crate) fn resolve_logistic_fit(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    sample_set_id: &str,
    chromosome: &str,
) -> Result<PhenotypeBundleResolution, String> {
    if processor.is_pair_declined(sample_set_id, &phenotype.id) {
        return Ok(PhenotypeBundleResolution::Skipped);
    }
    let null_model =
        match processor.get_precomputed_null_model(phenotype, chromosome, sample_set_id, false) {
            Ok(model) => model,
            Err(e) => {
                let decision = processor
                    .config
                    .fisher
                    .decide(FisherOpportunity::NoNullModel {
                        companion: processor.config.fe_score_row_mode,
                    });
                if let Some(reason) =
                    processor.unusable_null_model_reason(&phenotype.id, sample_set_id, chromosome)
                {
                    return Ok(fisher_only_or_skip(
                        decision,
                        GwasErrorKind::FisherFallbackDegenerateNullModel,
                        || reason,
                    ));
                }
                let interner = processor.string_interner();
                let triplet = crate::entities::GwasWorkUnit::new(
                    interner.intern(sample_set_id),
                    interner.intern(&phenotype.id),
                    interner.intern(chromosome),
                );
                processor.error_recorder().record(
                    &triplet,
                    crate::entities::GwasErrorKind::MissingPrecomputedNullModel,
                    Some(&e),
                );
                return Ok(fisher_only_or_skip(
                    decision,
                    GwasErrorKind::FisherFallbackNoNullModelAvailable,
                    || Arc::<str>::from(e),
                ));
            }
        };

    match &*null_model {
        NullModel::Logistic(_) => Ok(PhenotypeBundleResolution::Score(null_model)),
        NullModel::Firth(_) => Err(format!(
            "Block projection requires standard logistic null model for phenotype {}",
            phenotype.id
        )),
    }
}

/// One projection build seen by the test spy. The projection is held weakly.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct ProjectionBuild {
    pub(crate) sample_set_id: String,
    pub(crate) chromosome: String,
    pub(crate) projection: std::sync::Weak<PrecomputedProjection>,
}

#[cfg(test)]
static PROJECTION_BUILDS: std::sync::LazyLock<dashmap::DashMap<String, Vec<ProjectionBuild>>> =
    std::sync::LazyLock::new(dashmap::DashMap::new);

/// Record the projection builds of `phenotype_id` until
/// [`take_projection_builds`]. Unregistered phenotypes are not recorded, so
/// each test uses its own ids.
#[cfg(test)]
pub(crate) fn spy_projection_builds(phenotype_id: &str) {
    PROJECTION_BUILDS.insert(phenotype_id.to_string(), Vec::new());
}

#[cfg(test)]
pub(crate) fn projection_builds(phenotype_id: &str) -> Vec<ProjectionBuild> {
    PROJECTION_BUILDS
        .get(phenotype_id)
        .map(|builds| builds.clone())
        .unwrap_or_default()
}

#[cfg(test)]
pub(crate) fn take_projection_builds(phenotype_id: &str) -> Vec<ProjectionBuild> {
    PROJECTION_BUILDS
        .remove(phenotype_id)
        .map(|(_, builds)| builds)
        .unwrap_or_default()
}

/// A new `PrecomputedProjection` for one phenotype. Derives the eligible
/// cohort and the sample-present indices from the null fit's
/// `dense_indexing`, and gathers the Firth null state on those samples.
/// A Firth-only fit is an error.
fn build_projection(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    null_model: &NullModel,
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
    chromosome: &str,
    loco_active: bool,
) -> Result<Arc<PrecomputedProjection>, String> {
    let logistic_fit = match null_model {
        NullModel::Logistic(fit) => fit,
        NullModel::Firth(_) => {
            return Err(format!(
                "build_projection: phenotype {} resolved to Firth, expected Logistic",
                phenotype.id
            ));
        }
    };
    let dense_indexing = &logistic_fit.dense_indexing;
    let mut sample_indices = Vec::new();
    let mut dense_indices = Vec::new();
    for (master_idx, dense_idx) in dense_indexing.iter() {
        if dense_idx < logistic_fit.weights.len()
            && is_usable_weight(logistic_fit.weights[dense_idx])
        {
            sample_indices.push(master_idx);
            dense_indices.push(dense_idx);
        }
    }

    // `fit_present_mask` is samples present in the null fit. When LOCO
    // is loaded, the null fit excludes samples lacking a LOCO offset
    // for this (sample_set, phenotype, chromosome) tuple, so this mask
    // is the LOCO-presence input for the eligible cohort.
    let fit_present_mask = dense_indexing.present_master_indices();
    let loco_present = if loco_active {
        Some(&fit_present_mask)
    } else {
        None
    };
    let cohort = crate::vectorized_batch_processor::PhenotypeEligibleCohort::for_binary(
        sample_filter,
        phenotype,
        loco_present,
        |n_before, n_after| {
            processor.record_loco_coverage_delta(
                sample_set_id,
                &phenotype.id,
                chromosome,
                n_before,
                n_after,
            );
        },
    );
    let pair = VariantPhenotypePair {
        variant_id: format!("projection_{}", phenotype.id),
        phenotype_id: processor.intern(&phenotype.id),
    };
    // With Firth fallback off the precompute fits no Firth null model, so
    // there is nothing to gather.
    let firth = match processor.config.enable_firth_fallback {
        true => crate::vectorized_batch_processor::null_model::gather_firth_null(
            processor,
            phenotype,
            chromosome,
            sample_set_id,
            &sample_indices,
        ),
        false => Err(crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed),
    };
    let new_projection = precompute_projection_matrices_from_pair(
        processor,
        &pair,
        logistic_fit,
        &sample_indices,
        &dense_indices,
        sample_set_id,
        cohort,
        phenotype,
        firth,
    )?;
    let projection = Arc::new(new_projection);
    #[cfg(test)]
    if let Some(mut builds) = PROJECTION_BUILDS.get_mut(&phenotype.id) {
        builds.push(ProjectionBuild {
            sample_set_id: sample_set_id.to_string(),
            chromosome: chromosome.to_string(),
            projection: Arc::downgrade(&projection),
        });
    }
    Ok(projection)
}

/// Resolve the per-triplet Firth state for one phenotype: the projection's
/// Firth null state, or the error its gather failed with, which every Firth
/// row of the pair carries. Without a Firth null fit it falls back to the
/// processor's precompute-failure ledger to distinguish "Firth null fit
/// failed for this triplet" from "no Firth precompute was attempted".
/// Block setup is the sole consumer of `firth_precompute_failures`; per-row
/// code reads only the resulting `FirthBlockState` view.
fn resolve_firth_state(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    sample_set_id: &str,
    chromosome: &str,
    projection: &PrecomputedProjection,
) -> crate::vectorized_batch_processor::FirthBlockState {
    use crate::vectorized_batch_processor::firth_path::FirthNullError;
    if !processor.config.enable_firth_fallback {
        return crate::vectorized_batch_processor::FirthBlockState::Disabled;
    }
    match projection.firth_null() {
        Ok(_) => crate::vectorized_batch_processor::FirthBlockState::OnProjection,
        Err(FirthNullError::Unprepared(error)) => {
            crate::vectorized_batch_processor::FirthBlockState::Unavailable {
                error: Arc::clone(error),
            }
        }
        Err(FirthNullError::NotPrecomputed | FirthNullError::NotFirth) => match processor
            .get_firth_precompute_failure_reason(&phenotype.id, sample_set_id, chromosome)
        {
            Some(reason) => crate::vectorized_batch_processor::FirthBlockState::PrecomputeFailed {
                reason: Arc::<str>::from(reason),
            },
            None => crate::vectorized_batch_processor::FirthBlockState::Disabled,
        },
    }
}

/// Build per-phenotype hot-loop bundles for the block. Composes
/// `resolve_logistic_fit`, the projection `processor.projection_home`
/// keeps for the chromosome (or `build_projection`), and
/// `resolve_firth_state`, so the dependency between fit -> projection ->
/// firth_state is explicit in the function body. Phenotypes whose standard null fit is missing are
/// either dropped (`Skipped`) or routed to a `FisherOnly` bundle when the
/// Fisher policy emits for them, so the scheduler still sees one bundle
/// per visible phenotype.
pub(crate) fn build_phenotype_projection_bundles<'a>(
    processor: &VectorizedBatchProcessor,
    phenotypes: &'a [PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
    chromosome: &Arc<str>,
    loco_active: bool,
) -> Result<Vec<PhenotypeBundle<'a>>, String> {
    let home = processor.projection_home(chromosome)?;
    let mut bundles: Vec<PhenotypeBundle<'a>> = Vec::with_capacity(phenotypes.len());
    let mut seen: HashSet<&str> = HashSet::with_capacity(phenotypes.len());

    for phenotype in phenotypes {
        if !seen.insert(phenotype.id.as_str()) {
            continue;
        }
        let null_model =
            match resolve_logistic_fit(processor, phenotype, sample_set_id, chromosome)? {
                PhenotypeBundleResolution::Score(model) => model,
                PhenotypeBundleResolution::FisherOnly(cause) => {
                    bundles.push(build_fisher_only_bundle(
                        processor,
                        phenotype,
                        sample_filter,
                        cause,
                    ));
                    continue;
                }
                PhenotypeBundleResolution::Skipped => continue,
            };
        let projection = home.get_or_build(&phenotype.id, sample_set_id, || {
            build_projection(
                processor,
                phenotype,
                &null_model,
                sample_filter,
                sample_set_id,
                chromosome,
                loco_active,
            )
        })?;
        let firth_state =
            resolve_firth_state(processor, phenotype, sample_set_id, chromosome, &projection);
        bundles.push(PhenotypeBundle::Score(PhenotypeProjectionBundle {
            phenotype,
            projection,
            firth_state,
        }));
    }

    Ok(bundles)
}

/// Build the eligible cohort for a phenotype whose standard null fit is
/// missing. Without a null fit we have no LOCO-derived presence mask, so
/// the cohort is built with `loco_present = None`; this matches the
/// upstream behaviour where the null-miss Fisher fallback uses
/// the cohort the score path would have built before LOCO masking.
#[inline]
fn build_fisher_only_bundle<'a>(
    processor: &VectorizedBatchProcessor,
    phenotype: &'a PhenotypeBitmap,
    sample_filter: &SampleFilterBuilder,
    cause: FisherOnlyCause,
) -> PhenotypeBundle<'a> {
    let cohort = crate::vectorized_batch_processor::PhenotypeEligibleCohort::for_binary(
        sample_filter,
        phenotype,
        None,
        |_, _| {},
    );
    let master_n = u32::try_from(processor.master_sample_ids().len()).unwrap_or(u32::MAX);
    PhenotypeBundle::FisherOnly {
        phenotype,
        cohort,
        cause,
        harmonization_coding: processor.harmonization_coding(master_n),
    }
}

#[cfg(test)]
mod nonzero_weight_mask_tests {
    use super::{build_nonzero_weight_mask, is_usable_weight, MIN_USABLE_WEIGHT};

    #[test]
    fn is_usable_weight_zero_and_subthreshold_excluded() {
        assert!(!is_usable_weight(0.0));
        assert!(!is_usable_weight(MIN_USABLE_WEIGHT));
        assert!(!is_usable_weight(MIN_USABLE_WEIGHT / 2.0));
        assert!(!is_usable_weight(-MIN_USABLE_WEIGHT));
    }

    #[test]
    fn is_usable_weight_above_threshold_included() {
        assert!(is_usable_weight(MIN_USABLE_WEIGHT * 10.0));
        assert!(is_usable_weight(0.25));
        assert!(is_usable_weight(-0.25));
    }

    #[test]
    fn build_mask_excludes_subthreshold_weights_only() {
        let sample_indices = vec![10_usize, 11, 12, 13];
        let weights = vec![
            0.0,
            MIN_USABLE_WEIGHT / 2.0,
            MIN_USABLE_WEIGHT * 100.0,
            0.25,
        ];
        let mask = build_nonzero_weight_mask(&sample_indices, Some(&weights));
        assert!(!mask.contains(10));
        assert!(!mask.contains(11));
        assert!(mask.contains(12));
        assert!(mask.contains(13));
        assert_eq!(mask.cardinality(), 2);
    }

    #[test]
    fn build_mask_with_no_weights_falls_back_to_all_samples() {
        let sample_indices = vec![1_usize, 4, 9];
        let mask = build_nonzero_weight_mask(&sample_indices, None);
        assert!(mask.contains(1));
        assert!(mask.contains(4));
        assert!(mask.contains(9));
        assert_eq!(mask.cardinality(), sample_indices.len() as u64);
    }

    #[test]
    fn build_mask_handles_weight_slice_shorter_than_indices() {
        let sample_indices = vec![100_usize, 200, 300];
        let weights = vec![0.25, 0.25];
        let mask = build_nonzero_weight_mask(&sample_indices, Some(&weights));
        assert!(mask.contains(100));
        assert!(mask.contains(200));
        assert!(!mask.contains(300));
    }
}

#[cfg(test)]
mod design_row_tests {
    use std::collections::HashSet;
    use std::sync::Arc;

    use croaring::Bitmap;
    use ndarray::Array2;

    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
    use empiroar_core::phenotype::PhenotypeBitmap;
    use empiroar_identity::sample_utils::{SampleFilterBuilder, SampleSet};

    use crate::entities::NullModel;
    use crate::loco_offset_repo::{LocoOffsetData, LocoOffsetRepository};
    use crate::vectorized_batch_processor::shared::ComplementScope;
    use crate::vectorized_batch_processor::variant_selection::VariantSelection;
    use crate::vectorized_batch_processor::{
        VectorizedBatchConfig, VectorizedBatchProcessor, VectorizedBatchProcessorBuilder,
    };

    /// Samples `s0..s47`; `pop1` is the even ones. Every value below is a
    /// function of the sample number, not of its master index.
    const N: usize = 48;
    const SET: &str = "pop1";
    /// Not `p`. Other tests in this crate precompute that phenotype on
    /// `pop1` in parallel, and the preflight record is keyed only by
    /// `(sample set, phenotype)`.
    const PHENOTYPE: &str = "design-row-p";

    /// Where `pop1` sits in the master list.
    #[derive(Clone, Copy, Debug)]
    enum Layout {
        /// Every sample: `pop1` is every other master index.
        Interleaved,
        /// `pop1` only: its master indices are its projection positions.
        Compact,
    }

    /// `[intercept, z, w]`, or `[intercept, z, singleton, w]`. The singleton
    /// is a two-level column whose minority value occurs once on the even
    /// samples preflight actually fits, so the low-contrast screen drops it
    /// before rank or the IRLS verdict. The reduced design keeps columns
    /// `[0, 1, 3]` of four, which is not a prefix.
    #[derive(Clone, Copy, Debug)]
    enum Design {
        Full,
        Duplicated,
    }

    fn z(sample: usize) -> f64 {
        ((sample * 5) % 11) as f64 * 0.3
    }

    fn w(sample: usize) -> f64 {
        ((sample * 7) % 13) as f64 * 0.2 - 1.0
    }

    struct Fixture {
        /// Sample number of each master index.
        samples: Vec<usize>,
    }

    impl Fixture {
        fn new(layout: Layout) -> Self {
            let samples = match layout {
                Layout::Interleaved => (0..N).collect(),
                Layout::Compact => (0..N).step_by(2).collect(),
            };
            Self { samples }
        }

        fn ids(&self) -> Vec<String> {
            self.samples.iter().map(|k| format!("s{k}")).collect()
        }

        fn masters(&self, keep: impl Fn(usize) -> bool) -> Bitmap {
            (0..self.samples.len() as u32)
                .filter(|&i| keep(self.samples[i as usize]))
                .collect()
        }

        fn pop1(&self) -> Bitmap {
            self.masters(|k| k % 2 == 0)
        }

        fn covariates(&self, design: Design) -> Array2<f64> {
            let n = self.samples.len();
            let p = match design {
                Design::Full => 3,
                Design::Duplicated => 4,
            };
            let mut covariates = Array2::<f64>::zeros((n, p));
            for (i, &sample) in self.samples.iter().enumerate() {
                covariates[[i, 0]] = 1.0;
                covariates[[i, 1]] = z(sample);
                match design {
                    Design::Full => covariates[[i, 2]] = w(sample),
                    // Column 2 is 1.0 on one even sample and 0.0 on every
                    // other sample. Low contrast uses exact equality on the
                    // LOCO-valid rows, so the drop does not depend on the
                    // rank tolerance or on the IRLS verdict.
                    Design::Duplicated => {
                        covariates[[i, 2]] = if sample == 0 { 1.0 } else { 0.0 };
                        covariates[[i, 3]] = w(sample);
                    }
                }
            }
            covariates
        }

        fn offsets(&self) -> LocoOffsetRepository {
            let ids = self.ids();
            let offsets = self
                .pop1()
                .iter()
                .map(|i| {
                    let k = self.samples[i as usize];
                    (ids[i as usize].clone(), 0.05 * ((k % 5) as f64 - 2.0))
                })
                .collect();
            let mut repo = LocoOffsetRepository::new();
            repo.insert_for_test(
                SET.to_string(),
                PHENOTYPE.to_string(),
                LocoOffsetData {
                    chromosome_offsets: [("chr1".to_string(), offsets)].into(),
                    sample_ids: ids.clone(),
                },
                &ids,
            );
            repo
        }

        /// Score, SPA and Firth on every row. Firth takes the sparse carrier
        /// path, or with `dense_firth` the dense residualized one.
        fn processor(
            &self,
            design: Design,
            loco: bool,
            dense_firth: bool,
        ) -> VectorizedBatchProcessor {
            let defaults = VectorizedBatchConfig::default();
            let mut config = VectorizedBatchConfig {
                covariate_preflight_auto_remediate: matches!(design, Design::Duplicated),
                spa_enabled: true,
                spa_pthresh: 1.0,
                spa_z_threshold: 0.0,
                firth_pvalue_threshold: 1.0,
                firth_sparse_mac_threshold: match dense_firth {
                    true => 0,
                    false => defaults.firth_sparse_mac_threshold,
                },
                ..defaults
            };
            config.set_min_cell_count_threshold(0);
            config.set_fet_sparse_fallback(0, 0.0);
            let covariates = self.covariates(design);
            let names = (0..covariates.ncols())
                .map(|j| match j {
                    0 => "intercept".to_string(),
                    j => format!("cov{j}"),
                })
                .collect();
            let n = self.samples.len() as u32;
            let builder = VectorizedBatchProcessorBuilder::new(
                self.ids(),
                config,
                Arc::new(crate::error_ledger::NoOpGwasRecorder),
                DatasetGenotypeCoding::STANDARD,
            )
            .with_covariates(covariates, Bitmap::from_range(0..n))
            .with_covariate_column_names(names);
            match loco {
                true => builder.with_loco_offset_repository(Arc::new(self.offsets())),
                false => builder,
            }
            .build()
            .expect("processor")
        }

        /// `pop1`'s rows, sorted, each `f64` printed exactly by `Debug`.
        fn rows(&self, processor: &VectorizedBatchProcessor) -> Vec<String> {
            let n = self.samples.len() as u32;
            let phenotype = PhenotypeBitmap {
                id: PHENOTYPE.to_string(),
                cases: self.masters(|k| k % 3 == 0 || k % 10 == 4),
                missing: Bitmap::new(),
            };
            let pop1: Vec<u32> = self.pop1().to_vec();
            let ancestry = SampleSet::from_indices(&pop1, SET.to_string());
            let filter = SampleFilterBuilder::from_sample_count(n).with_ancestry_filter(&ancestry);
            let chromosomes: HashSet<String> = ["chr1".to_string()].into();
            processor
                .fit_null_models(
                    std::slice::from_ref(&phenotype),
                    SET,
                    Some(&self.pop1()),
                    Some(&chromosomes),
                )
                .expect("null models");
            processor
                .open_chromosome_scope("chr1", |_, _| true)
                .expect("the scope opens");
            let variants: Vec<ETXRoaringGenotype> = [3usize, 4, 7]
                .into_iter()
                .map(|stride| {
                    let mut variant = ETXRoaringGenotype::new(format!("chr1:{stride}:A:G"));
                    variant.encoded_homs = self.masters(|k| (k / 2) % stride == 0);
                    variant.hets = self.masters(|k| (k / 2) % stride == 1);
                    variant
                })
                .collect();
            let (rows, _) = processor
                .process_binary_within(
                    &variants,
                    VariantSelection::All {
                        batch_len: variants.len(),
                    },
                    &[phenotype],
                    &filter,
                    SET,
                    ComplementScope::Master {
                        master_n_samples: n,
                    },
                )
                .expect("binary block");
            let mut rows: Vec<String> = rows.iter().map(|row| format!("{row:?}")).collect();
            rows.sort();
            rows
        }
    }

    /// A carrier's master index is mapped to its projection position, which
    /// indexes the covariate rows, weights and residuals. A set whose
    /// samples are every other master sample writes the rows of the same set
    /// alone in the master list, where the two indices agree: score, SPA and
    /// both Firth paths match bit for bit.
    #[test]
    fn a_sample_sets_rows_do_not_depend_on_its_master_positions() {
        for (loco, dense_firth) in [(false, false), (true, false), (false, true), (true, true)] {
            let case = format!("loco={loco} dense_firth={dense_firth}");
            let compact = Fixture::new(Layout::Compact);
            let expected = compact.rows(&compact.processor(Design::Full, loco, dense_firth));
            assert_eq!(expected.len(), 3, "{case}: {expected:#?}");
            for row in &expected {
                for field in ["spa_p_value: Some(", "firth_p_value: Some("] {
                    assert!(row.contains(field), "{case}: {field} {row}");
                }
            }
            let interleaved = Fixture::new(Layout::Interleaved);
            let rows = interleaved.rows(&interleaved.processor(Design::Full, loco, dense_firth));
            assert_eq!(rows, expected, "{case}");
        }
    }

    /// A pair whose null fit dropped a covariate column is scored on a
    /// compact copy of the kept columns, read by projection position, so its
    /// rows are the rows of a run whose design never had the dropped column,
    /// on the sparse and on the dense Firth path.
    #[test]
    fn a_remediated_pair_writes_the_rows_of_its_reduced_design() {
        for (loco, dense_firth) in [(false, false), (true, false), (false, true), (true, true)] {
            let case = format!("loco={loco} dense_firth={dense_firth}");
            let fixture = Fixture::new(Layout::Interleaved);
            let remediated = fixture.processor(Design::Duplicated, loco, dense_firth);
            let remediated_rows = fixture.rows(&remediated);
            // The cached standard fit is the design the score path used.
            // The view is the same drop, reported for run metadata.
            let phenotype = PhenotypeBitmap {
                id: PHENOTYPE.to_string(),
                cases: Bitmap::new(),
                missing: Bitmap::new(),
            };
            let fit = remediated
                .get_precomputed_null_model(&phenotype, "chr1", SET, false)
                .unwrap_or_else(|error| panic!("{case}: {error}"));
            let NullModel::Logistic(fit) = &*fit else {
                panic!("{case}: cached null model is not the standard logistic fit");
            };
            assert_eq!(fit.kept_columns.as_deref(), Some(&[0, 1, 3][..]), "{case}");
            let views = remediated.preflight_remediation_views();
            assert_eq!(views.len(), 1, "{case}");
            assert_eq!(views[0].dropped_covariates, ["cov2"], "{case}");

            let reduced_rows = fixture.rows(&fixture.processor(Design::Full, loco, dense_firth));
            assert_eq!(reduced_rows.len(), 3, "{case}");
            for row in &reduced_rows {
                assert!(row.contains("firth_p_value: Some("), "{case}: {row}");
            }
            assert_eq!(remediated_rows, reduced_rows, "{case}");
        }
    }
}
