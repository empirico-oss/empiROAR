//! How K traits become K² ordered pairs without doing K² of the expensive work.
//!
//! # The problem this module exists to prevent
//!
//! [`SumstatSource::load`](empiroar_sumstats::SumstatSource::load) is per-trait
//! and returns an owned `Vec<SumstatRow>`.
//! [`LdMatrixSource::signed_r`](crate::ld_source::LdMatrixSource::signed_r)
//! returns an owned [`LdMatrix`] per call. Nothing in either signature says how
//! often to call them, so the obvious all-pairs runner calls both once per
//! ordered pair: **O(K²) sumstats loads and O(K²) LD builds**, where O(K) of each
//! would do.
//!
//! The structural fact that makes O(K) possible: **for a fixed exposure, the
//! candidate instrument set is constant across every outcome.** Instrument
//! discovery and selection depend on the exposure's own association statistics,
//! not the outcome's. So the exposure's rows and the LD matrix over them can be
//! built once and reused for every outcome.
//!
//! [`LdMatrix::subset`](crate::ld_source::LdMatrix::subset) already exists
//! precisely to enable that — build `R` once over the candidate set, subset it to
//! whatever survives harmonization against each outcome. But nothing documented
//! or enforced the pattern, so the obvious implementation would not find it. That
//! is what [`ExposureWorkUnit`] and [`InstrumentHarmonizer`] are for: they make
//! exposure-major iteration the *natural* shape and the O(K²) version the
//! awkward one to write.
//!
//! # The intended loop
//!
//! ```text
//! let plan = PairPlan::resolve(&policy, &traits)?;   // which pairs, before any read
//! validate_trait_ids(OUTCOME_ID, &plan.outcome_ids(&traits))?;  // before any compute
//!
//! for exposure in plan.exposures() {                           // O(K)
//!     let discovered = exposure_source.scan(&significant)?;    // 1 discovery scan
//!     let rows = exposure_source.load(&ids_of(&discovered))?;  // 1 sumstats load
//!     let ld = ld_source.signed_r(&ids_of(&rows))?;            // 1 LD build
//!     let unit = ExposureWorkUnit::new(exposure_id, rows, Some(ld))?;
//!
//!     // Exposure-side selection: once per exposure, not once per pair.
//!     let kept = selector_chain.apply(unit.candidate_view())?;
//!
//!     for outcome in plan.outcome_slots(exposure) {       // O(K) per exposure, at most
//!         if outcome == exposure { continue }
//!
//!         // Comparisons, not work: this is the only step that can reduce the
//!         // *pair* count, and it is the last one before the load is paid.
//!         let under_screen = PairUnderScreen::new(
//!             unit.candidate_view(), outcome_id, p_index.correlation_for(..));
//!         if screen.verdict(under_screen).is_some_and(|v| v.declines()) {
//!             record_decline(..); continue                 // no outcome load
//!         }
//!
//!         let rows = outcome_source.load(unit.outcome_filter())?;    // per pair
//!         let pair = harmonizer.harmonize(&unit, outcome_id, rows)?;
//!         let surviving = pair.instruments().variants();
//!         let ld = unit.ld_for(surviving)?;              // subset, not rebuild
//!         let mask = unit.project_mask(surviving, &kept)?;   // reindex, not reuse
//!         // ... apply any PairInstrumentSelector to `mask`, then fit every
//!         //     method against pair.instruments().retain(&mask)?.dataset(ld.as_ref())
//!     }
//! }
//! ```
//!
//! Six lines carry the whole design, so each is worth naming.
//!
//! `PairPlan::resolve(..)` is what makes the two loop bounds a *decision* rather than
//! the panel. Both default to the whole panel and neither has to: the pair count is the
//! term that decides whether a run is minutes or weeks, and the policy is the only lever
//! that reduces it before any statistic is read. See
//! [`PairPolicy`](crate::runner::PairPolicy), and note that resolving it first is also
//! what narrows the next line.
//!
//! `validate_trait_ids(OUTCOME_ID, ..)` is not decoration. Trait ids become Hive
//! partition values, and the writer refuses anything outside `[A-Za-z0-9._-]` —
//! which a GWAS `phenotype_id` is not obliged to be. Validating up front costs a
//! charset scan per id; discovering it at the first write costs the O(K²) fits that
//! came before. It covers the ids the *plan* writes rather than every source's: an id
//! only has to be a legal partition value if the run writes it.
//! [`ExposureWorkUnit::new`] validates the exposure side itself, so the runner's
//! remaining duty is the outcome side, which is what that line covers. See
//! [`validate_trait_ids`](crate::results::validate_trait_ids).
//!
//! `selector_chain.apply(unit.candidate_view())` sits **outside** the outcome
//! loop. That is only possible because
//! [`InstrumentSelector`](crate::instruments::InstrumentSelector) reads
//! [`ExposureCandidates`] rather than a harmonized
//! [`MrDataset`](crate::data::MrDataset): a rule that needed the outcome could not
//! be hoisted, so selection would cost O(K²) *and* would put the outcome read in
//! front of the pruning decision that might have skipped it. See
//! [`crate::instruments`] for why the one genuinely pair-dependent rule gets its
//! own seam rather than dragging the rest inside with it.
//!
//! `screen.verdict(..)` sits **above** the outcome load, and that ordering is the
//! only reason the screen is worth having: it is the sole step in this loop that can
//! reduce the *pair* count rather than the cost of a pair, and every line below it
//! has already been paid for. Placing it after the load — the natural place, since
//! that is where a pair's data first exists — would leave a screen that reports
//! which work was wasted instead of avoiding it. See the `screen` module for the
//! f-sensitivity table, and for why the screen ships disabled.
//!
//! `unit.ld_for(...)` is where a naive implementation would call
//! `ld_source.signed_r(...)` again.
//!
//! `unit.project_mask(surviving, &kept)` is the price of hoisting selection, and the
//! line most easily left out: `kept` is indexed by candidates, the harmonized set by
//! whatever survived. Reusing `kept` directly does not fail — it attributes each
//! exclusion to whichever variant now occupies that position. It is to the mask what
//! `ld_for` is to `R`, which is why both take `surviving`. See
//! [`ExposureWorkUnit::project_mask`].
//!
//! Peak memory is one exposure's candidate set plus one outcome's rows, so
//! nothing needs an unbounded cache.
//!
//! # Why one load per pair is irreducible, and why that is not the end of it
//!
//! **Per pair, the load cannot be shared.** Each outcome load is filtered to a
//! *different* exposure's candidate id set ([`ExposureWorkUnit::outcome_filter`]),
//! so the K loads of one outcome across K exposures ask for K different row
//! subsets. Reducing them to O(K) would mean loading each outcome's rows once,
//! unfiltered, and keeping all K in memory — an unbounded cache proportional to the
//! whole dataset, which is the thing the per-pair filter exists to avoid. That part
//! stands.
//!
//! **The conclusion does not stand.** The K² loads are individually small and pushed
//! down to the reader, so the approach looks like the right trade rather than a gap.
//! Both premises are true and the conclusion
//! does not follow, because it reasons about the cost of *one* load and the count is
//! what binds. At the K = 1000 this module's docs reason about, 10⁶ loads is a few
//! hours parallel and the claim is harmless. At K = 15,000 it is 2.25×10⁸ loads —
//! ~20 h on 64 cores of pure round-trip latency before a single row is decoded — and
//! the claim actively discourages the one fix that works.
//!
//! Making each load cheap and making there be fewer loads are independent levers,
//! and this seam only ever pulled the first. The second is the `screen` module, which
//! is why the loop above consults it before the load: at f = 1% of pairs surviving,
//! the same run is ~12 min. So the honest statement is that **one load per surviving
//! pair is irreducible, and the number of surviving pairs is not.**
//!
//! What *is* worth doing later, and is not done here because it belongs to the
//! runner rather than this seam: the outer loop is embarrassingly parallel across
//! exposures, and each work unit is independent. That is a `rayon` concern for
//! whoever writes the runner.

use std::sync::Arc;

use empiroar_storage::partition_columns;
use empiroar_sumstats::{SumstatRow, VariantFilter};

use crate::correlation::LabelIndex;
use crate::data::{
    require_ld_indexed_by, ExclusionReason, ExposureCandidates, HarmonizedInstruments,
    InstrumentMask,
};
use crate::error::{CausalError, CausalErrorKind};
use crate::ld_source::LdMatrix;
use crate::method::assert_shareable;
use crate::results::validate_trait_id;

/// Names the index set [`ExposureWorkUnit::project_mask`] resolves against, for
/// [`resolve_indices`]' error message.
const CANDIDATE_SET: &str = "exposure's candidate set";

/// Everything shared across every outcome for one exposure: loaded once, subset
/// per pair.
///
/// Holding this by value in the outer loop is what bounds LD builds to O(K). It
/// is deliberately not a cache keyed by exposure — a cache would grow with K and
/// invite an O(K²) loop to "work anyway, just slowly". One live unit at a time
/// makes the exposure-major structure a consequence of ownership rather than of
/// discipline.
///
/// Deliberately **not** `Clone`. A unit owns an entire candidate set and an
/// `LdMatrix`, so a derived `Clone` would offer the per-pair copy this module
/// exists to prevent, and offer it as the path of least resistance. A runner
/// parallelizing across exposures moves units between threads, which needs no
/// clone; anything that genuinely wants a copy can rebuild one from its parts.
#[derive(Debug)]
pub struct ExposureWorkUnit {
    exposure_id: Arc<str>,
    candidates: Vec<SumstatRow>,
    ld: Option<LdMatrix>,
    /// Built once, not per outcome. See [`ExposureWorkUnit::candidate_ids`].
    candidate_ids: Vec<Arc<str>>,
    /// Resolves a harmonized variant id back to its candidate position.
    ///
    /// Built once, for the same reason as the two fields above, and it is the one
    /// of the three that would otherwise be rebuilt **twice per pair** — once
    /// inside [`ExposureWorkUnit::ld_for`]'s `subset` and once inside
    /// [`ExposureWorkUnit::project_mask`] — and this constructor also builds and
    /// discards an identical map to check the ids for duplicates. Three
    /// constructions of one map where one serves, in the module whose purpose is
    /// removing per-pair repetition. See [`LabelIndex`] for the measurement.
    candidate_index: LabelIndex,
    /// Built once, not per outcome. See [`ExposureWorkUnit::outcome_filter`].
    outcome_filter: VariantFilter,
}

/// The unit's own docs say a runner "moves units between threads", which is a claim
/// about this type rather than about its contents. See [`assert_shareable`].
const _: () = assert_shareable::<ExposureWorkUnit>();

impl ExposureWorkUnit {
    /// Assemble a unit from an exposure's selected instruments and the LD over
    /// them.
    ///
    /// `ld`, when present, must be indexed by exactly `candidates`' variant ids in
    /// exactly their order — the same contract
    /// [`LdMatrixSource::signed_r`](crate::ld_source::LdMatrixSource::signed_r)
    /// imposes. Validated here rather than trusted, because a work unit whose LD
    /// index has drifted from its candidate order produces a plausible wrong
    /// estimate for every outcome it is reused against, which is K wrong answers
    /// from one mistake.
    ///
    /// `exposure_id` is validated as a partition value
    /// ([`validate_trait_id`]) **here**, and this
    /// is the whole reason the check exists at this seam: a unit is built once per
    /// exposure, so an id the writer will refuse fails before *any* of that
    /// exposure's K outcome pairs are fitted, rather than after all of them. A GWAS
    /// `phenotype_id` is not obliged to be a legal partition value — auto-discovered
    /// names like `"Body mass index (BMI)"` are not — so this is a realistic input.
    ///
    /// Candidate ids must also be **unique**, for the same once-per-exposure reason.
    /// Both per-pair operations resolve a harmonized variant id back to one candidate
    /// position — [`ExposureWorkUnit::ld_for`] for its LD row,
    /// [`ExposureWorkUnit::project_mask`] for its exclusion reason — and both resolve a
    /// duplicate to its *first* occurrence. So a repeated id does not fail; it silently
    /// hands the second occurrence the first's correlations and reason.
    pub fn new(
        exposure_id: Arc<str>,
        candidates: Vec<SumstatRow>,
        ld: Option<LdMatrix>,
    ) -> Result<Self, CausalError> {
        // Before the emptiness and alignment checks: this one costs a charset scan
        // of one short string, and failing it invalidates everything below.
        validate_trait_id(partition_columns::EXPOSURE_ID, &exposure_id)?;
        if candidates.is_empty() {
            return Err(CausalError::analysis(
                CausalErrorKind::InsufficientInstruments,
                format!("{exposure_id} has no candidate instruments"),
            ));
        }
        if let Some(matrix) = &ld {
            require_ld_indexed_by(&exposure_id, &candidates, matrix)?;
        }
        let candidate_ids: Vec<Arc<str>> = candidates
            .iter()
            .map(|row| row.variant_id.clone())
            .collect();
        // The duplicate check and the per-pair position lookup are the same map, so
        // it is built once and kept rather than built for the check and discarded.
        let candidate_index = LabelIndex::unique(&candidate_ids).map_err(|duplicate| {
            CausalError::analysis(
                CausalErrorKind::IncompatibleMatrixDimensions,
                format!(
                    "{exposure_id}: candidate {} appears at both index {} and index {}; candidate \
                     ids must be unique for an LD row and an exclusion reason to resolve to one \
                     variant",
                    duplicate.label, duplicate.first, duplicate.second
                ),
            )
        })?;

        let outcome_filter = VariantFilter::all().with_ids(candidate_ids.iter().cloned());
        Ok(ExposureWorkUnit {
            exposure_id,
            candidates,
            ld,
            candidate_ids,
            candidate_index,
            outcome_filter,
        })
    }

    pub fn exposure_id(&self) -> &Arc<str> {
        &self.exposure_id
    }

    /// The exposure's candidate instruments, in matrix order.
    pub fn candidates(&self) -> &[SumstatRow] {
        &self.candidates
    }

    /// The candidate variant ids, in the same order — the index space an exposure-side
    /// [`InstrumentMask`] is written in.
    ///
    /// Built once in [`ExposureWorkUnit::new`] for the reason
    /// [`ExposureWorkUnit::outcome_filter`] gives: it is a function of the candidate set
    /// alone, so rebuilding it per pair would be O(K² x J) `Arc` clones in the module
    /// that exists to remove per-pair repetition.
    pub fn candidate_ids(&self) -> &[Arc<str>] {
        &self.candidate_ids
    }

    pub fn n_candidates(&self) -> usize {
        self.candidates.len()
    }

    /// LD over the candidates, when the configured methods need it.
    ///
    /// `None` is a legitimate configuration, not a missing value — see
    /// [`IdentityLdSource`](crate::ld_source::IdentityLdSource).
    pub fn ld(&self) -> Option<&LdMatrix> {
        self.ld.as_ref()
    }

    /// The exposure-only view that
    /// [`InstrumentSelector`](crate::instruments::InstrumentSelector) reads.
    ///
    /// The reason this is a method on the work unit rather than something the
    /// runner assembles: the unit is the only place the candidate rows and the LD
    /// matrix are known to be indexed identically, because
    /// [`ExposureWorkUnit::new`] is what checked it. Handing the pair out from
    /// here means a selector cannot be given a mismatched pair, and the runner
    /// never has to remember the invariant.
    ///
    /// Free to call: the view borrows, and it is `Copy`, so a chain of rules
    /// passes it along without touching the candidate set. Constructing it cannot
    /// fail in practice — the length agreement it re-checks was established by
    /// this unit's own constructor — so the `expect` documents an invariant rather
    /// than hiding a fallible path.
    pub fn candidate_view(&self) -> ExposureCandidates<'_> {
        ExposureCandidates::new(&self.exposure_id, &self.candidates, self.ld.as_ref())
            .expect("ExposureWorkUnit::new validated the LD/candidate alignment")
    }

    /// The filter to load the outcome side of a pair with.
    ///
    /// Pushes the candidate id set down to the reader, so an outcome load returns
    /// the few hundred rows this exposure cares about rather than the whole trait.
    /// This is why the outcome loads stay small even though there are K² of them.
    ///
    /// Borrowed, and built once in [`ExposureWorkUnit::new`] rather than per call:
    /// the filter is a function of the candidate set alone, so it is *identical*
    /// for every outcome this unit is used against. Returning a fresh
    /// `VariantFilter` here would hash J variant ids into a new set once per pair —
    /// O(K² x J) hashing and K² allocations — which is the same per-pair repetition
    /// this module exists to remove, in the module that removes it.
    pub fn outcome_filter(&self) -> &VariantFilter {
        &self.outcome_filter
    }

    /// The LD submatrix over `surviving`, in that order.
    ///
    /// The per-pair operation: harmonization against an outcome drops candidates
    /// the outcome lacks or cannot be aligned to, and `R` must shrink with them or
    /// every downstream index misaligns. Errors on a variant that was not a
    /// candidate rather than silently returning a smaller matrix.
    ///
    /// Returns `None` when the unit carries no LD, which is not a failure.
    ///
    /// Resolves through this unit's own candidate index rather than letting the
    /// matrix build one per call. That is sound *here specifically* because
    /// [`ExposureWorkUnit::new`] validated that the matrix is indexed by exactly
    /// these candidate ids in exactly this order — the same validation that makes
    /// [`ExposureWorkUnit::candidate_view`] safe. It is why
    /// `LdMatrix::subset_with_index` is crate-private: the invariant belongs to
    /// this constructor, not to its callers.
    pub fn ld_for(&self, surviving: &[Arc<str>]) -> Result<Option<LdMatrix>, CausalError> {
        match &self.ld {
            Some(matrix) => matrix
                .subset_with_index(&self.candidate_index, surviving)
                .map(Some),
            None => Ok(None),
        }
    }

    /// The exposure-side mask, reindexed onto the instruments that survived
    /// harmonization.
    ///
    /// The mask's counterpart to [`ExposureWorkUnit::ld_for`], needed for the same
    /// reason: an exposure-side mask is indexed by candidates, a harmonized set by
    /// whatever survived, so index `i` means different variants on the two sides.
    /// Pass both the same `surviving` slice and the mask, the matrix and the effect
    /// arrays share one index space.
    ///
    /// Skipping it raises nothing, which is why this is a named method rather than a
    /// note: [`InstrumentMask::exclude`] ignores an out-of-range index and
    /// [`InstrumentMask::is_kept`] reports one as excluded, so a pair-level rule
    /// handed an unprojected mask records its reasons against other variants and
    /// returns `Ok`.
    ///
    /// Reasons travel with their variants, so a candidate that survived
    /// harmonization but failed a selection rule stays excluded. Candidates
    /// harmonization dropped are absent from `surviving`, and recording their
    /// verdict is [`HarmonizedPair::dropped`]'s job — between the two, every
    /// candidate is still accounted for.
    ///
    /// Resolution is by variant id, so `surviving` may be in any order, matching
    /// `ld_for`. Errors when `exposure_side` is not a mask over this unit's
    /// candidates, or when `surviving` names a non-candidate — an
    /// [`InstrumentHarmonizer`] contract violation.
    pub fn project_mask(
        &self,
        surviving: &[Arc<str>],
        exposure_side: &InstrumentMask,
    ) -> Result<InstrumentMask, CausalError> {
        if exposure_side.len() != self.candidates.len() {
            return Err(CausalError::analysis(
                CausalErrorKind::IncompatibleMatrixDimensions,
                format!(
                    "{}: mask covers {} instruments but the exposure has {} candidates",
                    self.exposure_id,
                    exposure_side.len(),
                    self.candidates.len()
                ),
            ));
        }
        let indices = self.candidate_index.resolve(surviving, CANDIDATE_SET)?;
        let mut projected = InstrumentMask::keep_all(surviving.len());
        for (target, &source) in indices.iter().enumerate() {
            if let Some(reason) = exposure_side.exclusion(source) {
                projected.exclude(target, reason.clone());
            }
        }
        Ok(projected)
    }
}

/// Aligns an exposure's candidates against one outcome's rows onto a common
/// effect allele.
///
/// # Why the exposure side is borrowed and the outcome side owned
///
/// This asymmetry is the fan-out pattern encoded in the signature, and it is the
/// decision this seam exists to fix in place before five method tracks are
/// written against it.
///
/// The exposure side is `&[SumstatRow]`: it belongs to an
/// [`ExposureWorkUnit`] that outlives every pair it participates in, and taking
/// it by value would mean cloning the candidate set once per outcome — K² clones
/// of a few-hundred-row vector. Real, though not enormous. The stronger reason is
/// legibility: the borrow says *this side is shared across outcomes*, so a reader
/// implementing the runner sees the exposure-major loop in the type. An owned
/// exposure side would leave the pattern purely conventional, and a naive O(K²)
/// implementation would type-check just as well.
///
/// The outcome side is `Vec<SumstatRow>`: it is loaded per pair, consumed once,
/// and dropped. Owning it lets an implementor swap alleles in place via
/// [`SumstatRow::swapped_effect_allele`] without a second allocation.
///
/// # The obligation implementors inherit
///
/// The returned [`HarmonizedInstruments`] must be indexed by a subset of the work
/// unit's candidates, and the caller pairs it with
/// [`ExposureWorkUnit::ld_for`] over the same ids in the same order. An
/// implementor that reorders or renames instruments breaks the LD alignment
/// silently — which, per this crate's module docs, produces a plausible wrong
/// causal estimate rather than an error. Hence the contract is stated here rather
/// than left to each implementor.
pub trait InstrumentHarmonizer: Send + Sync {
    /// Align `outcome` against `unit`'s candidates, dropping what cannot be
    /// aligned.
    ///
    /// Returns the instruments that survived, one [`InstrumentAlignment`] per
    /// survivor, and — because harmonization is one of the two layers that drop
    /// variants — the ids that did not, so the runner can record them in the
    /// per-instrument table rather than losing them.
    ///
    /// The alignments are not optional bookkeeping: they carry the only copy of the
    /// harmonized alleles, the flip flags, and each side's allele-signed p-value and
    /// frequency, none of which survive into [`HarmonizedInstruments`] and none of
    /// which the caller can recover. See [`InstrumentAlignment`].
    ///
    /// # Which exclusion reasons an implementor may emit
    ///
    /// Exactly two, and stating them here is what keeps the result table's
    /// vocabulary closed rather than leaving the first implementor to guess:
    ///
    /// - [`ExclusionReason::MissingInOutcome`] — the candidate is absent from the
    ///   outcome dataset, so no ratio is computable. No detail needed; the reason
    ///   is complete on its own.
    /// - [`ExclusionReason::HarmonizationFailed`] — the candidate is present but
    ///   cannot be aligned onto a common effect allele. The ingestion layer's own
    ///   richer label (an allele mismatch, an unresolvable palindrome, a non-CPRA
    ///   variant id) goes in `cause` verbatim.
    ///
    /// The selection-layer reasons (`BelowPThreshold`, `LdPruned`,
    /// `WeakInstrument`, `SteigerReversed`, `ScreenedToOtherTrait`,
    /// `MethodRejected`) belong to other layers and must not be emitted here — a
    /// harmonizer that returned one would be claiming a judgement it is not in a
    /// position to make.
    ///
    /// # The caller's obligation on `outcome_id`
    ///
    /// **The runner must have called
    /// [`validate_trait_id`] on `outcome_id`
    /// before calling this.** A trait id becomes a Hive partition value, and the
    /// writer refuses anything outside `[A-Za-z0-9._-]`; discovering that after the
    /// pair is fitted wastes the fit. The exposure side is already covered, because
    /// [`ExposureWorkUnit::new`] validates it once per exposure — but a trait method
    /// cannot validate on an implementor's behalf without every implementor
    /// remembering to, which is exactly the kind of obligation that gets dropped. So
    /// it is stated here and belongs to the caller.
    fn harmonize(
        &self,
        unit: &ExposureWorkUnit,
        outcome_id: Arc<str>,
        outcome: Vec<SumstatRow>,
    ) -> Result<HarmonizedPair, CausalError>;
}

/// What alignment settled for one surviving instrument.
///
/// # Why this exists rather than being read back off the two datasets
///
/// [`HarmonizedInstruments`] deliberately carries only what an estimator weights:
/// betas, standard errors, sample sizes. Everything else about a variant — which
/// allele the two effects now refer to, whether getting there flipped the
/// exposure's original orientation, each side's p-value and allele frequency — is
/// *lost* at that boundary, and the per-instrument result table needs all of it.
///
/// The runner cannot reconstruct it. Allele frequency and p-value are allele-signed,
/// so reading them off the unharmonized candidate row reports the exposure
/// dataset's orientation for a row whose effect is stated in the *harmonized* one:
/// an `eaf` of 0.3 against a beta that belongs to the other allele. And
/// `allele_flipped` is not derivable at all from outside — only the harmonizer knows
/// whether it swapped. That column's own docs say a run whose flip flags disagree
/// with the LD orientation produces plausible wrong answers, which is precisely why
/// it is written out to be checkable; a runner that hardcoded `false` would make the
/// check vacuous and look like it had passed.
///
/// So alignment facts travel with the alignment, from the one layer that knows them.
/// Exposure and outcome fields are suffixed rather than positional for the reason
/// [`crate::data::ExposureAssociations`] gives: at this seam the two sides carry the
/// same types, and transposing them is silent.
#[derive(Debug, Clone, PartialEq)]
pub struct InstrumentAlignment {
    /// The allele both effects refer to after alignment.
    pub effect_allele: Arc<str>,
    pub other_allele: Arc<str>,
    /// True when the harmonized effect allele is **not the variant's ALT allele**,
    /// so this variant's row and column in the LD matrix must be negated in step.
    /// See [`crate::ld_source::LdMatrix::flip_signs`].
    ///
    /// # Why ALT is the reference, and not "the exposure dataset's orientation"
    ///
    /// Reading this field as flipped relative to the exposure dataset's own
    /// orientation does not work: a harmonizer that
    /// aligns onto the exposure's effect allele — which
    /// [`AlleleHarmonizer`](crate::harmonize::AlleleHarmonizer) does, because the
    /// exposure side is the one the LD matrix and candidate index were built
    /// against — never flips the exposure, so the flag would be constantly `false`
    /// and carry no information.
    ///
    /// ALT is the reference because it is the orientation `R` is computed in:
    /// genotype-derived correlations are signed against the alt dosage, which is
    /// what the genotype model counts (see [`crate::ld_source`]'s header). The
    /// paragraph below says this column is written out *so that it can be checked
    /// against the LD orientation*, and that is only a meaningful check if the flag
    /// is measured against the same reference the LD is.
    ///
    /// The two readings coincide for any ALT-oriented input, which every empiroar
    /// GWAS tree is; they diverge for a ref- or minor-oriented one, which is the
    /// case the flag exists to survive.
    pub allele_flipped: bool,
    /// Allele-invariant, so it needs no orientation note.
    pub chrom: Arc<str>,
    pub position: u32,
    pub eaf_exposure: Option<f64>,
    pub p_value_exposure: f64,
    pub eaf_outcome: Option<f64>,
    pub p_value_outcome: f64,
}

/// One harmonized (exposure, outcome) pair: the aligned instruments, what
/// alignment settled for each of them, and what it dropped.
///
/// The dropped ids are carried rather than discarded because this crate's "every
/// variant is accounted for" invariant means a variant that vanishes between
/// selection and fitting has to be explainable.
///
/// Constructed through [`HarmonizedPair::new`] rather than as a literal, because the
/// alignments have to stay positionally aligned with the instruments and nothing
/// downstream can notice when they do not — an off-by-one there attributes each
/// instrument's alleles and frequencies to its neighbour, in the table whose whole
/// purpose is being reconcilable against its input.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonizedPair {
    instruments: HarmonizedInstruments,
    alignments: Vec<InstrumentAlignment>,
    dropped: Vec<(Arc<str>, ExclusionReason)>,
}

impl HarmonizedPair {
    /// Assemble a pair, checking that `alignments` covers `instruments` one for one.
    ///
    /// Only the width is checkable here: an alignment carries no variant id, because
    /// duplicating the id would create a second place for it to disagree with the
    /// instrument index. Width is the failure that actually happens — a harmonizer
    /// that pushes an alignment on one branch and forgets it on another — and it is
    /// the one that silently shifts every subsequent instrument's alleles.
    pub fn new(
        instruments: HarmonizedInstruments,
        alignments: Vec<InstrumentAlignment>,
        dropped: Vec<(Arc<str>, ExclusionReason)>,
    ) -> Result<Self, CausalError> {
        if alignments.len() != instruments.n_instruments() {
            return Err(CausalError::analysis(
                CausalErrorKind::IncompatibleMatrixDimensions,
                format!(
                    "{}: harmonization returned {} alignments for {} instruments; each \
                     instrument's alleles and frequencies are read by position, so a short list \
                     attributes them to the wrong variants",
                    instruments.outcome_id(),
                    alignments.len(),
                    instruments.n_instruments()
                ),
            ));
        }
        Ok(HarmonizedPair {
            instruments,
            alignments,
            dropped,
        })
    }

    /// The aligned instruments, indexed by a subset of the unit's candidates.
    pub fn instruments(&self) -> &HarmonizedInstruments {
        &self.instruments
    }

    /// What alignment settled for each instrument, in
    /// [`HarmonizedInstruments::variants`] order.
    pub fn alignments(&self) -> &[InstrumentAlignment] {
        &self.alignments
    }

    /// The LD sign correction for each instrument, in
    /// [`HarmonizedInstruments::variants`] order.
    ///
    /// `flip[i] == true` means instrument `i`'s harmonized effect allele is not the
    /// allele its correlations were computed against, so its row and column in `R`
    /// must be negated — see [`InstrumentAlignment::allele_flipped`] for why ALT is
    /// that reference, and [`crate::ld_source::LdMatrix::flip_signs`] for the
    /// operation.
    ///
    /// # Why this is a method rather than left to callers to assemble
    ///
    /// The flags live one per alignment and the matrix wants them as a slice
    /// positionally matching its variant order. Those two orders agree only because
    /// [`HarmonizedPair::new`] checked that `alignments` covers `instruments` one for
    /// one — so gathering them is exactly as safe as this type's own invariant, and
    /// no safer if done outside it. A caller that built the vector by iterating
    /// something else (the *dropped* list, the candidate set, the mask) would get a
    /// well-formed vector of the wrong length or the wrong order, and
    /// `flip_signs` can only catch the length.
    pub fn ld_sign_flips(&self) -> Vec<bool> {
        self.alignments
            .iter()
            .map(|alignment| alignment.allele_flipped)
            .collect()
    }

    /// Candidate ids harmonization dropped, each with its reason.
    ///
    /// Typed as [`ExclusionReason`] rather than a free-form `String`. A looser type
    /// would undermine the very design
    /// `ExclusionReason`'s docs describe: the result table has exactly **one**
    /// `exclusion_reason` column, whose vocabulary stays closed and enumerable
    /// from that enum, and the ingestion layer's richer detail rides inside
    /// [`ExclusionReason::HarmonizationFailed`]'s `cause` rather than becoming a
    /// second set of labels. A `String` here invited the first implementor to
    /// invent strings that drift from that taxonomy — the exact failure the enum
    /// exists to prevent. Nothing is lost: verbatim detail still travels, just
    /// inside the variant that is documented to carry it.
    pub fn dropped(&self) -> &[(Arc<str>, ExclusionReason)] {
        &self.dropped
    }

    /// Take the instruments out, leaving the audit trail behind.
    ///
    /// For a runner that has finished emitting per-instrument rows and wants to fit
    /// without cloning the arrays.
    pub fn into_instruments(self) -> HarmonizedInstruments {
        self.instruments
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_sumstats::{Allele, AllelePair, EffectOrientation, TestType};

    fn row(variant_id: &str, beta: f64) -> SumstatRow {
        SumstatRow {
            variant_id: Arc::from(variant_id),
            chrom: Arc::from("1"),
            position: 100,
            alleles: AllelePair::new(Allele::new("A"), Allele::new("G")),
            effect_orientation: Some(EffectOrientation::Alt),
            beta,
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

    fn unit_with_ld() -> ExposureWorkUnit {
        let candidates = vec![row("1:100:A:G", 0.2), row("1:200:A:G", 0.4)];
        let ld = LdMatrix::identity(ids(&["1:100:A:G", "1:200:A:G"]));
        ExposureWorkUnit::new(Arc::from("ldl"), candidates, Some(ld)).expect("valid unit")
    }

    #[test]
    fn a_unit_reports_its_exposure_and_candidates() {
        let unit = unit_with_ld();
        assert_eq!(unit.exposure_id().as_ref(), "ldl");
        assert_eq!(unit.n_candidates(), 2);
        assert!(unit.ld().is_some());
    }

    /// No LD is a configuration, not a failure: instruments already clumped to
    /// near-independence are what the standard estimators assume anyway.
    #[test]
    fn a_unit_without_ld_is_valid() {
        let unit = ExposureWorkUnit::new(Arc::from("ldl"), vec![row("1:100:A:G", 0.2)], None)
            .expect("no LD is legitimate");
        assert!(unit.ld().is_none());
        assert_eq!(
            unit.ld_for(&ids(&["1:100:A:G"])).expect("no LD to subset"),
            None
        );
    }

    /// An exposure id the writer would refuse must fail here, before any of that
    /// exposure's K outcome pairs are fitted — that early-failure position is the
    /// entire reason the check sits on this constructor. The id is the realistic
    /// bad case: a raw GWAS phenotype column name.
    ///
    /// Note it is rejected even though the candidates and LD are perfectly valid,
    /// which is what proves the check runs before, not after, the rest.
    #[test]
    fn an_exposure_id_the_writer_would_refuse_is_rejected_before_any_pair_work() {
        let err = ExposureWorkUnit::new(
            Arc::from("Body mass index (BMI)"),
            vec![row("1:100:A:G", 0.2), row("1:200:A:G", 0.4)],
            Some(LdMatrix::identity(ids(&["1:100:A:G", "1:200:A:G"]))),
        )
        .expect_err("spaces and parentheses cannot be a partition value");

        assert!(matches!(
            err,
            CausalError::InvalidTraitId {
                role: "exposure_id",
                ..
            }
        ));
        assert!(err.to_string().contains("Body mass index (BMI)"), "{err}");
        // A configuration failure, so it carries no per-pair taxonomy entry.
        assert_eq!(err.kind(), None);
    }

    /// The conventional case is unaffected — this is the guard not getting in the
    /// way of ids that are already fine, which every other test in this module
    /// relies on implicitly.
    #[test]
    fn a_conventional_exposure_id_is_accepted() {
        ExposureWorkUnit::new(
            Arc::from("ldl_cholesterol"),
            vec![row("1:100:A:G", 0.2)],
            None,
        )
        .expect("a legal partition value must be accepted");
    }

    #[test]
    fn a_unit_with_no_candidates_is_rejected_by_name() {
        let err = ExposureWorkUnit::new(Arc::from("ldl"), vec![], None).expect_err("must reject");
        assert_eq!(err.kind(), Some(CausalErrorKind::InsufficientInstruments));
        assert!(err.to_string().contains("ldl"), "{err}");
    }

    /// A work unit is reused against every outcome, so an LD matrix whose index
    /// has drifted from the candidate order would produce K wrong answers from
    /// one mistake. Rejected at construction, where it is one error instead.
    #[test]
    fn an_ld_matrix_of_the_wrong_size_is_rejected() {
        let err = ExposureWorkUnit::new(
            Arc::from("ldl"),
            vec![row("1:100:A:G", 0.2), row("1:200:A:G", 0.4)],
            Some(LdMatrix::identity(ids(&["1:100:A:G"]))),
        )
        .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("ldl"), "{err}");
    }

    /// Right size, wrong order — the dangerous case, because every dimension
    /// check passes and only the ids disagree.
    #[test]
    fn an_ld_matrix_in_a_different_order_than_the_candidates_is_rejected() {
        let err = ExposureWorkUnit::new(
            Arc::from("ldl"),
            vec![row("1:100:A:G", 0.2), row("1:200:A:G", 0.4)],
            // Same two variants, transposed.
            Some(LdMatrix::identity(ids(&["1:200:A:G", "1:100:A:G"]))),
        )
        .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("candidate order"), "{err}");
    }

    /// The pushdown filter is what keeps the K² outcome loads small: each asks
    /// for exactly this exposure's candidate ids.
    #[test]
    fn the_outcome_filter_pushes_down_the_candidate_ids() {
        let unit = unit_with_ld();
        let filter = unit.outcome_filter();
        let ids = filter.ids().expect("ids are pushed down");
        assert_eq!(ids.len(), 2);
        assert!(ids.contains("1:100:A:G"));
        assert!(ids.contains("1:200:A:G"));
        // Nothing else is constrained: the p-value screen already happened during
        // instrument selection on the exposure side, and applying it again to the
        // outcome would drop instruments for being *unassociated with the
        // outcome*, which is the null hypothesis rather than a defect.
        assert!(filter.max_p_value().is_none());
        assert!(filter.chromosomes().is_none());
    }

    /// The exposure-side selection surface: the view a unit hands out is aligned
    /// with the unit's own candidates and carries its LD, so a selector chain can
    /// run before any outcome exists.
    #[test]
    fn a_unit_hands_out_an_aligned_exposure_view() {
        let unit = unit_with_ld();
        let view = unit.candidate_view();

        assert_eq!(view.exposure_id().as_ref(), "ldl");
        assert_eq!(view.n_candidates(), unit.n_candidates());
        assert_eq!(
            view.variant_id(0).map(|id| id.as_ref()),
            Some("1:100:A:G"),
            "the view indexes the unit's candidate order"
        );
        let matrix = view.ld().expect("the unit carries LD");
        for (index, row) in view.rows().iter().enumerate() {
            assert_eq!(
                matrix.variants()[index],
                row.variant_id,
                "index {index} must mean one variant in rows and matrix alike"
            );
        }
    }

    /// A unit built without LD hands out a view without LD — "no LD" travels as a
    /// configuration rather than becoming a missing value at the seam.
    #[test]
    fn a_unit_without_ld_hands_out_a_view_without_ld() {
        let unit = ExposureWorkUnit::new(Arc::from("ldl"), vec![row("1:100:A:G", 0.2)], None)
            .expect("no LD is legitimate");
        assert!(unit.candidate_view().ld().is_none());
    }

    fn unit_of_three() -> ExposureWorkUnit {
        ExposureWorkUnit::new(
            Arc::from("ldl"),
            vec![
                row("1:100:A:G", 0.2),
                row("1:200:A:G", 0.4),
                row("1:300:A:G", 0.1),
            ],
            Some(LdMatrix::identity(ids(&[
                "1:100:A:G",
                "1:200:A:G",
                "1:300:A:G",
            ]))),
        )
        .expect("valid unit")
    }

    /// An exposure-side verdict on the *middle* candidate, chosen so that a
    /// projection which copies by position rather than by id lands somewhere
    /// observably wrong.
    fn mask_excluding_the_middle_candidate() -> InstrumentMask {
        let mut mask = InstrumentMask::keep_all(3);
        mask.exclude(
            1,
            ExclusionReason::WeakInstrument {
                f_statistic: 3.0,
                threshold: 10.0,
            },
        );
        mask
    }

    /// The regression this method exists for. The exposure-side chain rejected
    /// candidate 1 (`1:200:A:G`); harmonization then dropped candidate 0, so that
    /// variant sits at index **0** of the harmonized set. The reason has to move
    /// with it.
    ///
    /// A projection that copied slot-for-slot would leave `weak_instrument` at index 1,
    /// which holds `1:300:A:G` — a variant no rule ever rejected — and would report
    /// `1:200:A:G` as kept. Both halves are asserted; they are separately visible in the
    /// result table.
    #[test]
    fn a_projected_reason_follows_its_variant_rather_than_its_position() {
        let unit = unit_of_three();
        let surviving = ids(&["1:200:A:G", "1:300:A:G"]);

        let projected = unit
            .project_mask(&surviving, &mask_excluding_the_middle_candidate())
            .expect("valid projection");

        assert_eq!(projected.len(), 2, "the mask fits the harmonized set");
        assert_eq!(
            projected.exclusion(0).map(ExclusionReason::label),
            Some("weak_instrument"),
            "the reason moved from candidate index 1 to harmonized index 0"
        );
        assert!(
            projected.is_kept(1),
            "1:300:A:G was never rejected and must not inherit a reason"
        );
        assert_eq!(projected.n_kept(), 1);
    }

    /// The pair of calls a runner makes together must agree: given the same `surviving`
    /// slice, the mask's kept positions have to name the same variants as the matrix's
    /// index at those positions. That alignment is what the seam is for.
    #[test]
    fn a_projected_mask_and_the_subset_ld_share_one_index_space() {
        let unit = unit_of_three();
        let surviving = ids(&["1:200:A:G", "1:300:A:G"]);

        let mask = unit
            .project_mask(&surviving, &mask_excluding_the_middle_candidate())
            .expect("valid projection");
        let ld = unit
            .ld_for(&surviving)
            .expect("valid subset")
            .expect("unit carries LD");

        assert_eq!(mask.len(), ld.n());
        for (index, variant) in surviving.iter().enumerate() {
            assert_eq!(
                &ld.variants()[index],
                variant,
                "index {index} must mean one variant in the mask and the matrix"
            );
        }
        // Not just the same width: the excluded slot has to name the variant the
        // exposure side actually rejected, read off the matrix's own index.
        let excluded: Vec<&Arc<str>> = (0..mask.len())
            .filter(|&index| !mask.is_kept(index))
            .map(|index| &ld.variants()[index])
            .collect();
        assert_eq!(
            excluded,
            vec![&surviving[0]],
            "the mask and the matrix must disagree about nothing"
        );
        assert_eq!(excluded[0].as_ref(), "1:200:A:G");
    }

    /// Projecting onto the full candidate set in candidate order changes nothing. Worth
    /// pinning, because it is what makes the projection safe to call unconditionally —
    /// a runner never has to ask whether harmonization happened to drop anything.
    #[test]
    fn a_projection_that_drops_nothing_is_the_identity() {
        let unit = unit_of_three();
        let exposure_side = mask_excluding_the_middle_candidate();

        let projected = unit
            .project_mask(unit.candidate_ids(), &exposure_side)
            .expect("valid projection");

        assert_eq!(projected, exposure_side);
    }

    /// Resolution is by variant id, so a reordered survivor list is handled — the same
    /// latitude `ld_for` allows, since `LdMatrix::subset` returns its submatrix in the
    /// caller's order.
    #[test]
    fn a_projection_follows_a_reordered_survivor_list() {
        let unit = unit_of_three();
        // Candidate order is 100, 200, 300. The rejected variant is 200, and this
        // order moves it from index 1 to index 2 — deliberately, so that a
        // projection copying slot-for-slot cannot pass by landing on the same index
        // it started at.
        let surviving = ids(&["1:300:A:G", "1:100:A:G", "1:200:A:G"]);

        let projected = unit
            .project_mask(&surviving, &mask_excluding_the_middle_candidate())
            .expect("valid projection");

        assert_eq!(
            projected.exclusion(2).map(ExclusionReason::label),
            Some("weak_instrument"),
            "1:200:A:G is at index 2 of this survivor list, wherever it was before"
        );
        assert!(projected.is_kept(0));
        assert!(projected.is_kept(1));
    }

    /// A mask that is not over this unit's candidates is rejected rather than projected
    /// through whatever prefix happens to overlap. The realistic cause is a runner
    /// reusing another exposure's mask.
    #[test]
    fn projecting_a_mask_that_is_not_over_the_candidates_is_rejected() {
        let unit = unit_of_three();
        let err = unit
            .project_mask(&ids(&["1:200:A:G"]), &InstrumentMask::keep_all(2))
            .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("ldl"), "{err}");
    }

    /// A survivor that was never a candidate must fail, exactly as it does for
    /// `ld_for`: a harmonizer returning one has broken its documented contract, and
    /// inventing a mask slot for it would hide that.
    #[test]
    fn projecting_onto_a_non_candidate_is_rejected() {
        let unit = unit_of_three();
        let err = unit
            .project_mask(&ids(&["9:999:A:G"]), &InstrumentMask::keep_all(3))
            .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("9:999:A:G"), "{err}");
    }

    /// A repeated candidate id makes both per-pair operations ambiguous —
    /// `resolve_indices` resolves a duplicate to its first occurrence, so the
    /// second silently inherits the first's LD row and the first's exclusion
    /// reason. Rejected once per exposure rather than K times per run.
    #[test]
    fn duplicate_candidate_ids_are_rejected_at_construction() {
        let err = ExposureWorkUnit::new(
            Arc::from("ldl"),
            vec![
                row("1:100:A:G", 0.2),
                row("1:200:A:G", 0.4),
                row("1:100:A:G", 0.3),
            ],
            None,
        )
        .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("1:100:A:G"), "{err}");
        assert!(err.to_string().contains("index 0"), "{err}");
        assert!(err.to_string().contains("index 2"), "{err}");
    }

    /// The candidate index is one object for the unit's whole life, and both
    /// per-pair operations run against it without disturbing it.
    ///
    /// Asserted by pointer identity, the way `one_work_unit_serves_every_outcome`
    /// does for the outcome filter, because "built once" is not observable from the
    /// results — a rebuilt index resolves to the same positions and only costs
    /// more.
    ///
    /// **What this does not catch, stated rather than implied:** an edit that leaves
    /// the field alone and builds a *fresh local* index inside `ld_for` or
    /// `project_mask` is behaviour-identical, so it fails no test. Verified by
    /// mutation — substituting `LabelIndex::new(&self.candidate_ids)` inside
    /// `project_mask` passes all 243. Only review catches that, which is why the
    /// cost it reintroduces is written on the `candidate_index` field rather than
    /// left for a reader to infer. What this test does pin is that the index is
    /// long-lived and shared: a refresh, a rebuild on the unit itself, or a
    /// `&mut self` that swaps it fails here.
    #[test]
    fn the_candidate_index_is_built_once_and_used_by_both_per_pair_operations() {
        let unit = unit_of_three();
        let first = &unit.candidate_index as *const LabelIndex;

        for outcome in ["cad", "t2d", "stroke"] {
            let surviving = ids(&["1:300:A:G", "1:100:A:G"]);
            unit.ld_for(&surviving)
                .expect("valid subset")
                .expect("unit carries LD");
            unit.project_mask(&surviving, &InstrumentMask::keep_all(3))
                .expect("valid projection");
            assert_eq!(
                &unit.candidate_index as *const LabelIndex, first,
                "{outcome}: the candidate index must not be rebuilt per pair"
            );
        }
    }

    /// The candidate id order is the index space an exposure-side mask is written
    /// in, so it must match the candidate rows position for position.
    #[test]
    fn the_candidate_ids_are_the_candidate_order() {
        let unit = unit_of_three();
        assert_eq!(unit.candidate_ids().len(), unit.n_candidates());
        for (index, row) in unit.candidates().iter().enumerate() {
            assert_eq!(unit.candidate_ids()[index], row.variant_id);
        }
    }

    /// The per-pair operation: LD shrinks with whatever survived harmonization,
    /// in the surviving order.
    #[test]
    fn ld_is_subset_to_the_surviving_instruments() {
        let subset = unit_with_ld()
            .ld_for(&ids(&["1:200:A:G"]))
            .expect("valid subset")
            .expect("unit carries LD");
        assert_eq!(subset.n(), 1);
        assert_eq!(subset.variants(), ids(&["1:200:A:G"]).as_slice());
    }

    /// Subsetting to a variant that was never a candidate must fail rather than
    /// quietly returning a smaller matrix, which would misalign every index.
    #[test]
    fn subsetting_to_a_non_candidate_is_rejected() {
        let err = unit_with_ld()
            .ld_for(&ids(&["9:999:A:G"]))
            .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("9:999:A:G"), "{err}");
    }

    /// A dropped candidate carries a reason from the closed [`ExclusionReason`]
    /// vocabulary, not a free-form string, so an implementor cannot invent labels
    /// that drift from the result table's single `exclusion_reason` column. The
    /// ingestion layer's richer detail still travels — inside
    /// `HarmonizationFailed`'s `cause`, which is the variant documented to carry it.
    #[test]
    fn a_dropped_candidate_carries_a_reason_from_the_closed_vocabulary() {
        let dropped: Vec<(Arc<str>, ExclusionReason)> = vec![
            (Arc::from("1:100:A:G"), ExclusionReason::MissingInOutcome),
            (
                Arc::from("1:200:A:G"),
                ExclusionReason::HarmonizationFailed {
                    cause: "effect allele G matches neither T nor A".to_string(),
                },
            ),
        ];

        // Both render a stable label for the reason column and a non-empty detail,
        // which is what makes the per-instrument table an audit trail.
        assert_eq!(dropped[0].1.label(), "missing_in_outcome");
        assert_eq!(dropped[1].1.label(), "harmonization_failed");
        for (id, reason) in &dropped {
            assert!(!reason.detail().is_empty(), "{id} has no detail");
        }
        // The verbatim ingestion detail survives the trip.
        assert_eq!(
            dropped[1].1.detail(),
            "effect allele G matches neither T nor A"
        );
    }

    fn instruments_of(variants: &[&str], outcome: &str) -> HarmonizedInstruments {
        use crate::data::{ExposureAssociations, OutcomeAssociations};
        let j = variants.len();
        HarmonizedInstruments::new(
            ids(variants),
            ids(&["ldl"]),
            Arc::from(outcome),
            ExposureAssociations::new(
                ndarray::Array2::from_shape_vec((j, 1), vec![0.2; j]).expect("shape"),
                ndarray::Array2::from_shape_vec((j, 1), vec![0.02; j]).expect("shape"),
                ndarray::Array2::from_shape_vec((j, 1), vec![10_000.0; j]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(
                ndarray::Array1::from_vec(vec![0.1; j]),
                ndarray::Array1::from_vec(vec![0.01; j]),
                ndarray::Array1::from_vec(vec![20_000.0; j]),
            )
            .expect("outcome shapes agree"),
        )
        .expect("valid instruments")
    }

    fn alignment() -> InstrumentAlignment {
        InstrumentAlignment {
            effect_allele: Arc::from("A"),
            other_allele: Arc::from("G"),
            allele_flipped: false,
            chrom: Arc::from("1"),
            position: 100,
            eaf_exposure: Some(0.3),
            p_value_exposure: 1e-10,
            eaf_outcome: Some(0.31),
            p_value_outcome: 1e-4,
        }
    }

    /// A pair carries one alignment per instrument, and the accessors read them in
    /// the instrument order the LD matrix and the effect arrays already share.
    #[test]
    fn a_pair_carries_one_alignment_per_instrument() {
        let pair = HarmonizedPair::new(
            instruments_of(&["1:100:A:G", "1:200:A:G"], "cad"),
            vec![alignment(), alignment()],
            vec![(Arc::from("1:300:A:G"), ExclusionReason::MissingInOutcome)],
        )
        .expect("one alignment per instrument");

        assert_eq!(pair.instruments().n_instruments(), 2);
        assert_eq!(pair.alignments().len(), 2);
        assert_eq!(pair.dropped().len(), 1);
        assert_eq!(pair.into_instruments().outcome_id().as_ref(), "cad");
    }

    /// The regression this constructor exists for. Alignments are read by position,
    /// so a harmonizer that pushes one on the surviving branch and forgets it on
    /// another shifts every subsequent instrument's alleles and frequencies onto its
    /// neighbour — well-formed rows, wrong variants, in the table whose purpose is
    /// being reconcilable against its input.
    #[test]
    fn a_pair_whose_alignments_do_not_cover_its_instruments_is_rejected() {
        let err = HarmonizedPair::new(
            instruments_of(&["1:100:A:G", "1:200:A:G"], "cad"),
            vec![alignment()],
            Vec::new(),
        )
        .expect_err("one alignment cannot describe two instruments");

        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("cad"), "{err}");
        assert!(err.to_string().contains("1 alignments"), "{err}");
    }

    /// The point of the whole module, as an executable statement: one work unit
    /// serves every outcome, so K outcomes cost one LD build and K subsets rather
    /// than K builds.
    #[test]
    fn one_work_unit_serves_every_outcome() {
        let unit = unit_with_ld();
        let first = unit.outcome_filter() as *const VariantFilter;
        for outcome in ["cad", "t2d", "stroke"] {
            let filter = unit.outcome_filter();
            assert_eq!(
                filter.ids().map(|s| s.len()),
                Some(2),
                "{outcome}: the candidate set is constant across outcomes"
            );
            // The same filter, not an equal one rebuilt per pair.
            assert_eq!(
                filter as *const VariantFilter, first,
                "{outcome}: the outcome filter must be built once per work unit"
            );
            // Each outcome drops a different instrument; the same matrix serves.
            let surviving = if outcome == "cad" {
                ids(&["1:100:A:G"])
            } else {
                ids(&["1:200:A:G"])
            };
            assert_eq!(
                unit.ld_for(&surviving)
                    .expect("valid subset")
                    .expect("unit carries LD")
                    .n(),
                1
            );
        }
    }
}
