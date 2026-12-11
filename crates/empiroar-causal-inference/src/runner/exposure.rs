//! One exposure's work: build the unit once, then sweep every outcome.
//!
//! This is [`crate::fanout`]'s intended loop, executed. The module exists separately
//! from [`super`] so that the orchestration (threads, staging, metadata) and the
//! analysis (screen, harmonize, select, fit) are separately readable and separately
//! testable — the split pheno-assoc makes between its runner and its scheduler.
//!
//! # Which errors end the run and which end a pair
//!
//! The pair loop must not abort a K² run because one pair had too few instruments,
//! and must not carry on after the storage backend stopped answering. The taxonomy
//! already encodes the difference, so this module does not re-decide it:
//! [`CausalError::kind`] returns `Some` exactly for classified *analysis* failures
//! and `None` for configuration and I/O, whose docs say they "abort the run rather
//! than being counted per work unit".
//!
//! So: a `Some(kind)` error becomes a ledger record plus a failed `mr_results` row
//! and the loop continues; a `None` error propagates. One rule, applied at every
//! fallible step in the pair, rather than a judgement call per call site.

use std::sync::Arc;

use log::warn;

use empiroar_runtime::run_errors::{ErrorLedger, ErrorRecorder};
use empiroar_sumstats::VariantFilter;

use crate::data::{ExclusionReason, InstrumentMask};
use crate::error::{CausalError, CausalErrorKind};
use crate::estimate::MrEstimate;
use crate::fanout::{ExposureWorkUnit, HarmonizedPair};
use crate::ld_source::LdMatrix;
use crate::registry::{MethodHandle, MethodKind, MrMethodDescriptor};
use crate::results::{
    FailedFit, FailureCause, FitEnvironments, MrFitScope, MrInstrumentRow, MrResult,
};
use crate::screen::{PairScreen, PairUnderScreen, TraitCorrelationIndex};

use super::config::{DeclineRecording, PairwiseMrConfig};
use super::inputs::PairwiseMrInputs;
use super::pairs::PairPlan;
use super::sink::PairRows;
use super::tallies::CausalTallies;
use super::work_unit::CausalWorkUnit;

/// The ledger every task records into.
pub(super) type CausalLedger = ErrorLedger<CausalWorkUnit, CausalErrorKind, ()>;

/// A method, paired with the descriptor that named it.
///
/// The descriptor carries `analysis_type`, which every result row needs and a
/// [`MethodHandle`] does not have — resolving it per pair would mean a registry
/// lookup per pair for a fact that is constant for the run.
#[derive(Debug)]
pub(super) struct ResolvedMethod {
    pub descriptor: MrMethodDescriptor,
    pub handle: MethodHandle,
}

/// Everything constant for the whole run, shared by every exposure task.
///
/// Borrowed rather than cloned per task: at K = 15,000 the outcome id list alone is
/// 15,000 `Arc`s, and cloning it per exposure would be O(K²) refcount traffic in the
/// module whose purpose is avoiding per-pair repetition.
pub(super) struct RunContext<'a> {
    pub config: &'a PairwiseMrConfig,
    pub inputs: &'a PairwiseMrInputs<'a>,
    pub methods: &'a [ResolvedMethod],
    /// Which pairs to fit, resolved once. Both loops here read it: the fan-out picks
    /// its exposure from [`PairPlan::exposures`] and this module's outcome loop walks
    /// that exposure's slots rather than the whole panel.
    pub plan: &'a PairPlan,
    /// Whether any configured method or selector reads `R`, resolved once.
    ///
    /// When false the LD source is never consulted, so a run of independent-instrument
    /// methods pays nothing for a source it does not read — and `None` LD travels as a
    /// configuration rather than becoming a missing value.
    pub needs_ld: bool,
    pub screen: crate::screen::ThresholdPairScreen,
    pub correlation: Option<TraitCorrelationIndex<'a>>,
    /// The whole trait panel, positionally aligned with
    /// [`PairwiseMrInputs::sources`].
    ///
    /// Not the partition axis: that is [`PairPlan`]'s outcome axis, which is a subset
    /// in general. An outcome's *slot* is its
    /// [`PartitionRows`](empiroar_results::PartitionRows) bucket, and its panel
    /// position is how its source is found.
    pub trait_ids: &'a [Arc<str>],
    pub ledger: &'a CausalLedger,
    pub tallies: &'a CausalTallies,
}

impl RunContext<'_> {
    /// The discovery filter for one exposure: significance plus any chromosome
    /// restriction.
    ///
    /// Built per exposure rather than once per run because
    /// [`VariantFilter`] is not `Copy` and a source may hold onto it; the cost is one
    /// small allocation per exposure, which is O(K).
    fn discovery_filter(&self) -> VariantFilter {
        let mut filter =
            VariantFilter::all().with_max_p_value(self.config.effective_instrument_p_threshold());
        if let Some(chromosomes) = &self.config.chromosomes {
            filter = filter.with_chromosomes(chromosomes.iter().map(|c| c.as_str()));
        }
        filter
    }
}

/// Fit every pair the plan gives one exposure, returning its rows grouped by outcome
/// slot.
///
/// `exposure_index` indexes [`PairPlan::exposures`], **not** the panel — the plan's
/// exposure axis is a subset in general, and its order is the plan's. The panel
/// position it maps to indexes both [`PairwiseMrInputs::sources`] and
/// [`RunContext::trait_ids`].
///
/// A self pair is skipped: an exposure's causal effect on itself is not a quantity,
/// and harmonizing a trait against itself would report a perfect Wald ratio for every
/// instrument. Skipped here rather than filtered out of the plan, because the plan's
/// pair count is the accounting denominator and a filtered self pair would have to be
/// subtracted from it — see [`PairPlan::n_pairs`].
pub(super) fn fit_exposure(
    ctx: &RunContext<'_>,
    exposure_index: usize,
) -> Result<PairRows, CausalError> {
    let exposure_position = ctx.plan.exposures()[exposure_index];
    let slots = ctx.plan.outcome_slots(exposure_index);
    // Buckets are keyed on the plan's outcome axis, not the panel: a plan sweeping 3
    // outcomes of a 15,000-trait panel must not allocate 15,000 buckets per task.
    let mut rows = PairRows::with_capacity(ctx.plan.n_outcome_slots(), 1);

    let exposure_id = ctx.trait_ids[exposure_position].clone();
    let work_unit = CausalWorkUnit::new(&exposure_id);
    let source = &ctx.inputs.sources[exposure_position];

    // One discovery scan and one load per exposure. `scan` reads four columns and
    // `load` reads all of them, which is why discovery is not simply a filtered
    // `load`: the p-value threshold rejects the overwhelming majority of variants,
    // and paying the full projection for them is the difference the two read paths
    // exist to avoid.
    let discovered = source.scan(&ctx.discovery_filter())?;
    if discovered.is_empty() {
        // Not a failure of any pair: this exposure instruments nothing, so it has no
        // pairs at all. Recorded once against the exposure rather than K times.
        ctx.ledger.record(
            &work_unit,
            CausalErrorKind::InsufficientInstruments,
            Some("no variant reached the discovery threshold"),
        );
        ctx.tallies.note_exposure_without_instruments(slots.len());
        return Ok(rows);
    }
    let mut candidate_ids: Vec<Arc<str>> = discovered
        .into_iter()
        .map(|variant| variant.variant_id)
        .collect();

    // Applied between the scan and the load, so an excluded variant is never
    // projected: the scan reads four columns and the load reads all of them, which is
    // the whole reason the two paths exist. A selector would run after the load and
    // after harmonization instead, saving nothing.
    if let Some(allowlist) = ctx.inputs.instrument_allowlist {
        let n_discovered = candidate_ids.len();
        candidate_ids.retain(|variant_id| allowlist.admits(&exposure_id, variant_id));
        ctx.tallies.note_allowlist_matches(candidate_ids.len());
        if candidate_ids.is_empty() {
            // Warned per exposure, not only counted: an operator watching a long run
            // should see the first mismatch rather than learn of it from the sidecar.
            warn!(
                "instrument allowlist admitted none of the {n_discovered} variants \
                 reaching the discovery threshold for exposure '{exposure_id}'"
            );
            // The sibling of the no-discovery branch above, kept distinct in the
            // message: "nothing was significant" and "nothing significant was
            // allowed" are different operator mistakes, and a run whose allowlist
            // uses the wrong variant-id spelling reaches this for every exposure.
            ctx.ledger.record(
                &work_unit,
                CausalErrorKind::InsufficientInstruments,
                Some("no variant reaching the discovery threshold is in the instrument allowlist"),
            );
            ctx.tallies.note_exposure_without_instruments(slots.len());
            return Ok(rows);
        }
    }

    let candidates = source.load(&VariantFilter::all().with_ids(candidate_ids.iter().cloned()))?;

    // Asked of the source rather than of `candidate_ids`, because `load` drops rows
    // that are not weightable and the LD index must describe what actually loaded.
    let loaded_ids: Vec<Arc<str>> = candidates
        .iter()
        .map(|row| row.variant_id.clone())
        .collect();
    let ld = if ctx.needs_ld && !loaded_ids.is_empty() {
        Some(ctx.inputs.ld.signed_r(&loaded_ids)?)
    } else {
        None
    };

    // `new` validates the exposure id as a partition value and rejects an LD matrix
    // whose index has drifted — both once per exposure, before any of its K pairs.
    let unit = match ExposureWorkUnit::new(exposure_id.clone(), candidates, ld) {
        Ok(unit) => unit,
        Err(err) => return pair_independent_failure(ctx, &work_unit, err, slots.len(), &mut rows),
    };

    // Outside the outcome loop: this is the whole reason `InstrumentSelector` reads
    // an exposure-only view. See `crate::fanout`.
    let kept = match ctx.inputs.selectors.apply(unit.candidate_view()) {
        Ok(kept) => kept,
        Err(err) => return pair_independent_failure(ctx, &work_unit, err, slots.len(), &mut rows),
    };

    for &slot in slots {
        empiroar_core::cancel::check_cancelled()?;
        let outcome_position = ctx.plan.outcome_position(slot);
        let outcome_id = &ctx.trait_ids[outcome_position];
        let bucket = slot as usize;
        if outcome_position == exposure_position {
            ctx.tallies.note_self_pair_skipped();
            continue;
        }

        // Comparisons, not work: the last step before the load is paid for.
        let under_screen = PairUnderScreen::new(
            unit.candidate_view(),
            outcome_id,
            ctx.correlation
                .as_ref()
                .and_then(|index| index.correlation_for(&exposure_id, outcome_id)),
        );
        if let Some(verdict) = ctx.screen.verdict(under_screen) {
            if verdict.declines() {
                let detail = verdict
                    .decline_detail()
                    .unwrap_or_else(|| "screened".to_string());
                ctx.ledger.record(
                    &work_unit,
                    CausalErrorKind::ScreenedBeforeFitting,
                    Some(&detail),
                );
                ctx.tallies.note_declined();
                if ctx.config.decline_recording == DeclineRecording::PerPair {
                    // Estimate rows only. A declined pair emits no instrument rows,
                    // because it was never harmonized and nothing per-variant is
                    // known about it.
                    let scope = decline_scope(outcome_id);
                    let exposures = [exposure_id.clone()];
                    for method in ctx.methods {
                        let method_id: Arc<str> = Arc::from(method.descriptor.method_id);
                        let mut declined = MrResult::failed(
                            &scope,
                            &FailedFit {
                                exposure_ids: &exposures,
                                method_id: &method_id,
                                n_instruments_supplied: 0,
                                cause: FailureCause::classified(
                                    CausalErrorKind::ScreenedBeforeFitting,
                                    &detail,
                                ),
                            },
                        );
                        rows.estimates.extend(bucket, &mut declined);
                    }
                }
                continue;
            }
        }

        let outcome_rows = ctx.inputs.sources[outcome_position].load(unit.outcome_filter())?;
        let pair = match ctx
            .inputs
            .harmonizer
            .harmonize(&unit, outcome_id.clone(), outcome_rows)
        {
            Ok(pair) => pair,
            Err(err) => {
                record_pair_failure(ctx, &work_unit, outcome_id, bucket, 0, err, &mut rows)?;
                continue;
            }
        };

        if let Err(err) = fit_pair(ctx, &unit, &kept, pair, outcome_id, bucket, &mut rows) {
            record_pair_failure(
                ctx,
                &work_unit,
                outcome_id,
                bucket,
                unit.n_candidates() as u32,
                err,
                &mut rows,
            )?;
        }
    }

    Ok(rows)
}

/// The LD submatrix over `variants`, with the harmonization sign correction
/// applied.
///
/// # Why subsetting and flipping are one operation
///
/// [`ExposureWorkUnit::ld_for`] returns correlations signed against the **ALT**
/// allele, because that is the dosage the genotype model counts. Harmonization can
/// point an instrument's effect at the other allele, and when it does, that
/// variant's row and column in `R` must be negated to match. Doing the subset
/// without the flip does not fail, produce a malformed matrix, or trip any
/// dimension check — it produces a well-formed matrix describing the wrong signs,
/// and therefore a plausible causal estimate with the wrong value.
/// [`crate::ld_source`]'s header calls this the single most dangerous sign
/// convention in the crate.
///
/// So the two steps are composed here, in one function both call sites go through,
/// rather than left as two adjacent statements that a future edit could separate.
/// The pair loop needs the matrix twice — once over the harmonized set for the pair
/// selector, once over the retained set for the fit — and those are exactly the two
/// places a hand-written `ld_for` call could forget the flip.
///
/// Returns `None` when the unit carries no LD, which is not a failure: it is what
/// every run configured with [`IdentityLdSource`](crate::ld_source::IdentityLdSource)
/// and no LD-requiring method does, and the flip of an absent matrix is absent.
fn oriented_ld(
    unit: &ExposureWorkUnit,
    variants: &[Arc<str>],
    flips: &[bool],
) -> Result<Option<LdMatrix>, CausalError> {
    match unit.ld_for(variants)? {
        // `flip_signs` requires one flag per variant, so a flag vector gathered
        // over the wrong index space is rejected here rather than silently
        // mis-signing whichever variants it did cover.
        Some(matrix) => matrix.flip_signs(flips).map(Some),
        None => Ok(None),
    }
}

/// The sign flags for the instruments `mask` keeps, in retained order.
///
/// The flags arrive one per *harmonized* instrument, and selection then drops some
/// of them, so a flag vector reused whole against the retained matrix describes the
/// wrong variants above the first gap. This is the same index-space shift
/// [`ExposureWorkUnit::project_mask`] exists for, applied to the sign correction
/// instead of the exclusion reasons.
///
/// A named function rather than an inline `map` because the mistake it prevents is
/// invisible: `flip_signs` only checks the *length*, so an ungathered vector is
/// caught only when the mask happens to have dropped something — and a mask that
/// dropped nothing makes the bug disappear exactly in the tests most likely to be
/// written.
fn flips_for_retained(flips: &[bool], mask: &InstrumentMask) -> Vec<bool> {
    mask.kept_indices()
        .map(|index| flips.get(index).copied().unwrap_or(false))
        .collect()
}

/// Everything from a harmonized pair to its rows.
///
/// Split out so the error rule at the call site is one `match` rather than one per
/// fallible step: every failure inside here is about *this pair*, and the caller
/// classifies it once.
///
/// `bucket` is the outcome's slot on the plan's partition axis, kept separate from
/// `outcome_id` because the row carries the id and the staging carries the slot; the
/// two were the same number only while the plan was always the whole panel.
fn fit_pair(
    ctx: &RunContext<'_>,
    unit: &ExposureWorkUnit,
    exposure_side: &InstrumentMask,
    pair: HarmonizedPair,
    outcome_id: &Arc<str>,
    bucket: usize,
    rows: &mut PairRows,
) -> Result<(), CausalError> {
    let outcome_id = outcome_id.clone();
    let surviving = pair.instruments().variants().to_vec();
    let flips = pair.ld_sign_flips();
    let harmonized_ld = oriented_ld(unit, &surviving, &flips)?;

    // Reindexed, not reused: `exposure_side` is indexed by candidates and the
    // harmonized set by whatever survived, so index `i` means different variants on
    // the two sides. See `ExposureWorkUnit::project_mask`.
    let mut mask = unit.project_mask(&surviving, exposure_side)?;
    if let Some(selector) = ctx.inputs.pair_selector {
        let dataset = pair.instruments().dataset(harmonized_ld.as_ref());
        mask = selector.select(&dataset, &mask)?;
    }

    // Built before the retain, because a candidate the mask excludes still needs its
    // row: the per-instrument table is what makes an estimate's instrument count
    // reconcilable against its input, and a row is how an exclusion is explained.
    let mut instrument_rows = build_instrument_rows(&outcome_id, unit, &pair, &mask);

    let retained = pair.instruments().retain(&mask)?;
    let retained_flips = flips_for_retained(&flips, &mask);
    let retained_ld = oriented_ld(unit, retained.variants(), &retained_flips)?;
    let dataset = retained.dataset(retained_ld.as_ref());

    // Per-instrument diagnostics are properties of the fitted set, so they are
    // filled by walking the mask's kept positions in order — which is exactly the
    // retained index space.
    let f_statistics = dataset.instrument_f_statistics(0);
    let weights = dataset.outcome_weights();
    for (retained_index, harmonized_index) in mask.kept_indices().enumerate() {
        let row = &mut instrument_rows[harmonized_index];
        row.f_statistic = f_statistics.get(retained_index).copied();
        row.weight = weights.get(retained_index).copied();
        row.wald_ratio = match (row.beta_exposure, row.beta_outcome) {
            (Some(exposure), Some(outcome)) if exposure != 0.0 => Some(outcome / exposure),
            _ => None,
        };
    }
    rows.instruments.extend(bucket, &mut instrument_rows);

    let n_supplied = dataset.n_instruments() as u32;
    for method in ctx.methods {
        let scope = MrFitScope {
            outcome_id: outcome_id.clone(),
            analysis_type: Arc::from(method.descriptor.analysis_type),
            environments: FitEnvironments::single_dataset(),
        };
        let mut method_rows = match fit_one(&method.handle, &dataset) {
            Ok(estimate) => {
                record_caveats(ctx, unit, &estimate);
                ctx.tallies.note_estimate();
                MrResult::from_estimate(&scope, &estimate)
            }
            Err(err) => {
                let Some(kind) = err.kind() else {
                    // Configuration or I/O reached from inside a fit: not this pair's
                    // fault, and not survivable.
                    return Err(err);
                };
                let detail = err.to_string();
                ctx.ledger.record(
                    &CausalWorkUnit::new(unit.exposure_id()),
                    kind,
                    Some(&detail),
                );
                ctx.tallies.note_failed_fit();
                let method_id: Arc<str> = Arc::from(method.descriptor.method_id);
                MrResult::failed(
                    &scope,
                    &FailedFit {
                        exposure_ids: dataset.exposure_ids(),
                        method_id: &method_id,
                        n_instruments_supplied: n_supplied,
                        cause: FailureCause::classified(kind, &detail),
                    },
                )
            }
        };
        rows.estimates.extend(bucket, &mut method_rows);
    }

    Ok(())
}

/// Dispatch one fit, rejecting the two seams this stage does not drive.
///
/// The rejection is here *as well as* at configuration time: a method list is
/// validated up front (see [`super::resolve_methods`]) so a run fails before reading
/// anything, and this arm is the compile-time guarantee that adding a seam to the
/// registry cannot silently produce a run that writes no estimates for it. Both sites
/// name the stage that owns the seam rather than only refusing — see
/// [`unsupported_kind`].
fn fit_one(
    handle: &MethodHandle,
    dataset: &crate::data::MrDataset<'_>,
) -> Result<MrEstimate, CausalError> {
    match handle {
        MethodHandle::Univariable(estimator) => estimator.fit(dataset),
        MethodHandle::MultiEnvironment(estimator) => Err(unsupported_kind(
            estimator.method_id(),
            MethodKind::MultiEnvironment,
        )),
        MethodHandle::Network(estimator) => {
            Err(unsupported_kind(estimator.method_id(), MethodKind::Network))
        }
    }
}

/// The refusal for a method whose seam belongs to another stage, in one place.
///
/// One function rather than four literal sites, because the *stage name* is the part
/// that must not drift: a reader who hits this error at dispatch and the operator who
/// hits it at configuration have to be sent to the same entry point, and two copies of
/// a forward pointer is one copy that goes stale when the stage lands.
///
/// [`MethodKind::Univariable`] is unreachable by construction — it is the kind this
/// stage drives — and returning the analysis-shaped error for it would be a lie the
/// type system cannot catch, so it says so instead.
pub(super) fn unsupported_kind(method_id: &'static str, kind: MethodKind) -> CausalError {
    match kind {
        MethodKind::Univariable => CausalError::Output(format!(
            "{method_id} is univariable and this stage drives univariable methods; \
             reaching here is a bug in the caller, not a configuration error"
        )),
        MethodKind::MultiEnvironment => CausalError::UnsupportedMethodKind {
            method_id,
            kind: "multi-environment",
            stage: "run_multi_environment_mr",
            detail: "the pair loop supplies one dataset per pair, and several \
                     heterogeneous datasets for the same pair need a second source axis \
                     this stage's inputs do not have",
        },
        MethodKind::Network => CausalError::UnsupportedMethodKind {
            method_id,
            kind: "network",
            stage: "run_causal_network",
            detail: "network recovery reads the whole K x K matrix of pairwise estimates \
                     that this stage writes, so it is a second stage over this one's \
                     output rather than a method inside its loop",
        },
    }
}

/// One row per harmonized instrument plus one per candidate harmonization dropped.
///
/// Together those cover every candidate the exposure had, which is the crate's "every
/// variant is accounted for" invariant made concrete: a reported instrument count that
/// cannot be reconciled against the input is what this table exists to prevent.
///
/// Exposure statistics come from [`crate::fanout::InstrumentAlignment`] rather than
/// from the candidate rows, because allele frequency and p-value are allele-signed:
/// reading them off an unharmonized candidate reports the source's orientation beside
/// a beta stated in the harmonized one.
fn build_instrument_rows(
    outcome_id: &Arc<str>,
    unit: &ExposureWorkUnit,
    pair: &HarmonizedPair,
    mask: &InstrumentMask,
) -> Vec<MrInstrumentRow> {
    let instruments = pair.instruments();
    let dataset = instruments.dataset(None);
    let beta_exposure = dataset.beta_exposure();
    let se_exposure = dataset.se_exposure();
    let beta_outcome = dataset.beta_outcome();
    let se_outcome = dataset.se_outcome();

    let mut rows = Vec::with_capacity(instruments.n_instruments() + pair.dropped().len());
    for (index, variant_id) in instruments.variants().iter().enumerate() {
        let alignment = &pair.alignments()[index];
        let row = MrInstrumentRow {
            outcome_id: outcome_id.clone(),
            exposure_id: unit.exposure_id().clone(),
            variant_id: variant_id.clone(),
            chrom: alignment.chrom.clone(),
            position: alignment.position,
            effect_allele: alignment.effect_allele.clone(),
            other_allele: alignment.other_allele.clone(),
            allele_flipped: alignment.allele_flipped,
            // Column 0 of the exposure axis. Univariable is the only seam this runner
            // drives, so there is exactly one exposure; a multivariable fit would need
            // this table to gain an exposure dimension, which is a schema decision
            // rather than something to guess at here.
            beta_exposure: Some(beta_exposure[[index, 0]]),
            se_exposure: Some(se_exposure[[index, 0]]),
            p_value_exposure: Some(alignment.p_value_exposure),
            beta_outcome: Some(beta_outcome[index]),
            se_outcome: Some(se_outcome[index]),
            p_value_outcome: Some(alignment.p_value_outcome),
            eaf_exposure: alignment.eaf_exposure,
            eaf_outcome: alignment.eaf_outcome,
            // Filled by the caller for kept instruments only: both are properties of
            // the fitted set, and an excluded instrument carried neither.
            weight: None,
            f_statistic: None,
            wald_ratio: None,
            // Deliberately not computed. A leave-one-out estimate costs one extra fit
            // per instrument, so filling this column multiplies the run's fit cost by
            // the instrument count — tens of times, at this crate's scale — to produce
            // an influence diagnostic nothing yet reads. It belongs behind its own
            // flag rather than in every run's default cost.
            leave_one_out_beta: None,
            selected: true,
            exclusion_reason: None,
            exclusion_detail: None,
        };
        rows.push(match mask.exclusion(index) {
            Some(reason) => row.excluded(reason),
            None => row,
        });
    }

    for (variant_id, reason) in pair.dropped() {
        rows.push(dropped_instrument_row(outcome_id, unit, variant_id, reason));
    }
    rows
}

/// The row for a candidate harmonization could not align.
///
/// Every statistic is null, including the exposure's own. That is deliberate rather
/// than lazy: the columns are documented as post-harmonization values, and this
/// variant has no harmonized orientation to state them in. `chrom` and `position` are
/// allele-invariant and come from the candidate row, which is what makes the row
/// locatable.
fn dropped_instrument_row(
    outcome_id: &Arc<str>,
    unit: &ExposureWorkUnit,
    variant_id: &Arc<str>,
    reason: &ExclusionReason,
) -> MrInstrumentRow {
    let candidate = unit
        .candidates()
        .iter()
        .find(|row| &row.variant_id == variant_id);
    MrInstrumentRow {
        outcome_id: outcome_id.clone(),
        exposure_id: unit.exposure_id().clone(),
        variant_id: variant_id.clone(),
        chrom: candidate
            .map(|row| row.chrom.clone())
            .unwrap_or_else(|| Arc::from("")),
        position: candidate.map(|row| row.position).unwrap_or(0),
        effect_allele: Arc::from(""),
        other_allele: Arc::from(""),
        allele_flipped: false,
        beta_exposure: None,
        se_exposure: None,
        p_value_exposure: None,
        beta_outcome: None,
        se_outcome: None,
        p_value_outcome: None,
        eaf_exposure: None,
        eaf_outcome: None,
        weight: None,
        f_statistic: None,
        wald_ratio: None,
        leave_one_out_beta: None,
        selected: true,
        exclusion_reason: None,
        exclusion_detail: None,
    }
    .excluded(reason)
}

/// The scope a declined pair's row is written under.
///
/// `analysis_type` names the screen rather than a method, because no method ran. A row
/// claiming `mr_ivw_fe` for a pair IVW never saw would be indistinguishable from a
/// genuine IVW failure.
fn decline_scope(outcome_id: &Arc<str>) -> MrFitScope {
    MrFitScope {
        outcome_id: outcome_id.clone(),
        analysis_type: Arc::from("pair_screen"),
        environments: FitEnvironments::single_dataset(),
    }
}

/// Record an estimate's caveats, which are `Exception`-disposition kinds: the estimate
/// exists and the caller has to be told what is wrong with it.
fn record_caveats(ctx: &RunContext<'_>, unit: &ExposureWorkUnit, estimate: &MrEstimate) {
    if estimate.caveats.is_empty() {
        return;
    }
    let work_unit = CausalWorkUnit::new(unit.exposure_id());
    let detail = estimate.caveat_details();
    for kind in &estimate.caveats {
        ctx.ledger.record(&work_unit, *kind, detail.as_deref());
    }
    ctx.tallies.note_caveat();
}

/// Classify one pair's error: record it, emit its failed rows, and let the loop go on
/// — or propagate, when the taxonomy says the failure was not about this pair.
fn record_pair_failure(
    ctx: &RunContext<'_>,
    work_unit: &CausalWorkUnit,
    outcome_id: &Arc<str>,
    bucket: usize,
    n_instruments_supplied: u32,
    err: CausalError,
    rows: &mut PairRows,
) -> Result<(), CausalError> {
    let Some(kind) = err.kind() else {
        return Err(err);
    };
    let detail = err.to_string();
    ctx.ledger.record(work_unit, kind, Some(&detail));
    ctx.tallies.note_failed_fit();

    let exposures = [Arc::from(work_unit.exposure_id.as_str())];
    for method in ctx.methods {
        let scope = MrFitScope {
            outcome_id: outcome_id.clone(),
            analysis_type: Arc::from(method.descriptor.analysis_type),
            environments: FitEnvironments::single_dataset(),
        };
        let method_id: Arc<str> = Arc::from(method.descriptor.method_id);
        let mut failed = MrResult::failed(
            &scope,
            &FailedFit {
                exposure_ids: &exposures,
                method_id: &method_id,
                n_instruments_supplied,
                cause: FailureCause::classified(kind, &detail),
            },
        );
        rows.estimates.extend(bucket, &mut failed);
    }
    Ok(())
}

/// A failure before any pair existed — a rejected exposure id, a drifted LD index, an
/// exposure-side selector that could not run.
///
/// It invalidates every one of this exposure's pairs at once, so it is recorded once
/// and yields no rows: there is no outcome to attribute a row to, and inventing one
/// identical failure row per outcome would spend O(K) writes to restate one fact.
///
/// `n_pairs_abandoned` is what keeps the accounting closed anyway — the pairs are gone
/// from the output and still explained. The exposure is the only place that count is
/// known, since a plan need not give every exposure the same number of outcomes.
fn pair_independent_failure(
    ctx: &RunContext<'_>,
    work_unit: &CausalWorkUnit,
    err: CausalError,
    n_pairs_abandoned: usize,
    rows: &mut PairRows,
) -> Result<PairRows, CausalError> {
    let Some(kind) = err.kind() else {
        return Err(err);
    };
    ctx.ledger.record(work_unit, kind, Some(&err.to_string()));
    ctx.tallies.note_failed_exposure(n_pairs_abandoned);
    Ok(std::mem::replace(rows, PairRows::with_capacity(0, 0)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use empiroar_sumstats::{Allele, AllelePair, EffectOrientation, SumstatRow, TestType};
    use ndarray::array;

    use crate::ld_source::LdMatrix;

    fn candidate(variant_id: &str) -> SumstatRow {
        SumstatRow {
            variant_id: Arc::from(variant_id),
            chrom: Arc::from("1"),
            position: 100,
            alleles: AllelePair::new(Allele::new("G"), Allele::new("A")),
            effect_orientation: Some(EffectOrientation::Alt),
            beta: 0.2,
            se: 0.02,
            p_value: 1e-10,
            eaf: Some(0.3),
            n_samples: 10_000,
            n_cases: None,
            n_controls: None,
            test_type: TestType::LinearRegression,
        }
    }

    fn ids(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|n| Arc::from(*n)).collect()
    }

    /// Three correlated candidates, so a sign flip is observable.
    fn correlated_unit() -> ExposureWorkUnit {
        let names = ["1:100:A:G", "1:200:C:T", "1:300:A:G"];
        let candidates: Vec<SumstatRow> = names.iter().map(|n| candidate(n)).collect();
        let ld = LdMatrix::new(
            ids(&names),
            array![[1.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 1.0]],
        )
        .expect("valid matrix");
        ExposureWorkUnit::new(Arc::from("exposure"), candidates, Some(ld)).expect("valid unit")
    }

    /// With no instrument flipped the matrix is the plain subset, unchanged.
    #[test]
    fn no_flips_leaves_the_subset_untouched() {
        let unit = correlated_unit();
        let wanted = ids(&["1:100:A:G", "1:200:C:T", "1:300:A:G"]);

        let oriented = oriented_ld(&unit, &wanted, &[false, false, false])
            .expect("orients")
            .expect("the unit carries LD");
        assert_abs_diff_eq!(oriented.r(0, 1), 0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(oriented.r(1, 2), 0.2, epsilon = 1e-12);
        assert_abs_diff_eq!(oriented.r(0, 2), 0.1, epsilon = 1e-12);
    }

    /// One flipped instrument negates every correlation involving it and nothing
    /// else. This is the assertion that would fail if `ld_for`'s result reached an
    /// estimator without `flip_signs` — the defect this wiring closes.
    #[test]
    fn one_flipped_instrument_negates_only_its_own_correlations() {
        let unit = correlated_unit();
        let wanted = ids(&["1:100:A:G", "1:200:C:T", "1:300:A:G"]);

        let oriented = oriented_ld(&unit, &wanted, &[false, true, false])
            .expect("orients")
            .expect("the unit carries LD");
        // Instrument 1 flipped: its pairs with 0 and 2 change sign.
        assert_abs_diff_eq!(oriented.r(0, 1), -0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(oriented.r(1, 2), -0.2, epsilon = 1e-12);
        // The pair not involving it is unchanged.
        assert_abs_diff_eq!(oriented.r(0, 2), 0.1, epsilon = 1e-12);
        // And the diagonal survives, because a variant correlates with itself.
        for i in 0..3 {
            assert_abs_diff_eq!(oriented.r(i, i), 1.0, epsilon = 1e-12);
        }
    }

    /// Two flipped endpoints cancel. Getting this wrong corrupts every pair where
    /// both sides were swapped, which is common when one input used ref-major ids.
    #[test]
    fn two_flipped_endpoints_cancel() {
        let unit = correlated_unit();
        let wanted = ids(&["1:100:A:G", "1:200:C:T", "1:300:A:G"]);

        let oriented = oriented_ld(&unit, &wanted, &[true, false, true])
            .expect("orients")
            .expect("the unit carries LD");
        assert_abs_diff_eq!(oriented.r(0, 1), -0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(oriented.r(1, 2), -0.2, epsilon = 1e-12);
        // Both endpoints moved, so the two sign changes cancel.
        assert_abs_diff_eq!(oriented.r(0, 2), 0.1, epsilon = 1e-12);
    }

    /// A flag vector of the wrong width is rejected rather than mis-signing the
    /// variants it did cover. This is the only part of a mis-gathered flag vector
    /// that is mechanically detectable, which is why the gather has its own
    /// function and its own test below.
    #[test]
    fn a_flag_vector_of_the_wrong_width_is_rejected() {
        let unit = correlated_unit();
        let wanted = ids(&["1:100:A:G", "1:200:C:T"]);

        let err = oriented_ld(&unit, &wanted, &[false, true, false]).expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
    }

    /// A unit with no LD orients to nothing, which is not a failure — it is what
    /// every run using `IdentityLdSource` with no LD-requiring method does.
    #[test]
    fn a_unit_without_ld_orients_to_nothing() {
        let unit = ExposureWorkUnit::new(Arc::from("exposure"), vec![candidate("1:100:A:G")], None)
            .expect("valid unit");
        assert!(oriented_ld(&unit, &ids(&["1:100:A:G"]), &[true])
            .expect("orients")
            .is_none());
    }

    /// The flags shrink with the instruments. A mask that dropped the *middle*
    /// instrument is the case that matters: reusing the flag vector whole would
    /// give the third instrument the second's flag, which `flip_signs` cannot
    /// detect because the length is also wrong by one — and if two were dropped and
    /// one flag added, not even that.
    #[test]
    fn the_flags_are_gathered_over_the_masks_kept_positions() {
        let mut mask = InstrumentMask::keep_all(4);
        mask.exclude(1, ExclusionReason::MissingInOutcome);

        // Flags for the harmonized set: only instrument 2 is flipped.
        let flips = [false, false, true, false];
        // After dropping index 1, instrument 2 lands at retained position 1.
        assert_eq!(
            flips_for_retained(&flips, &mask),
            vec![false, true, false],
            "the surviving flags must follow their own variants"
        );
    }

    /// Gathering over a mask that keeps everything is the identity, so the common
    /// case cannot be where a gather bug hides.
    #[test]
    fn gathering_over_a_full_mask_is_the_identity() {
        let flips = [true, false, true];
        assert_eq!(
            flips_for_retained(&flips, &InstrumentMask::keep_all(3)),
            flips.to_vec()
        );
    }

    /// Subset-then-flip over a *retained* set: flip one instrument, exclude a
    /// different one, and the surviving matrix must carry the flipped instrument's
    /// sign change and no other. This is the composition `fit_pair` performs at its
    /// second `oriented_ld` call, and the case a naive ungathered flag vector gets
    /// wrong while still being the right length.
    #[test]
    fn the_retained_matrix_keeps_the_sign_of_the_instrument_that_flipped() {
        let unit = correlated_unit();
        // Harmonized set is all three; instrument 2 (`1:300:A:G`) is flipped.
        let flips = [false, false, true];
        let mut mask = InstrumentMask::keep_all(3);
        // Drop the middle one, so the flipped instrument's index moves from 2 to 1.
        mask.exclude(1, ExclusionReason::MissingInOutcome);

        let retained = ids(&["1:100:A:G", "1:300:A:G"]);
        let gathered = flips_for_retained(&flips, &mask);
        assert_eq!(gathered, vec![false, true]);

        let oriented = oriented_ld(&unit, &retained, &gathered)
            .expect("orients")
            .expect("the unit carries LD");
        // r(1:100, 1:300) was 0.1; exactly one endpoint flipped, so it negates.
        assert_abs_diff_eq!(oriented.r(0, 1), -0.1, epsilon = 1e-12);

        // Had the flags been reused whole (truncated to width 2 as [false, false]),
        // the sign would have stayed +0.1 — the silent wrong answer.
        let ungathered = oriented_ld(&unit, &retained, &[flips[0], flips[1]])
            .expect("orients")
            .expect("the unit carries LD");
        assert_abs_diff_eq!(ungathered.r(0, 1), 0.1, epsilon = 1e-12);
    }
}
