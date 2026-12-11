//! Deciding whether a pair is worth an outcome load, before paying for one.
//!
//! # The problem this module exists to prevent
//!
//! [`crate::fanout`] bounds the *expensive per-exposure* work to O(K) — one
//! discovery scan, one sumstats load, one LD build, one pass of exposure-side
//! selection. What it cannot bound is the pair count itself: every ordered pair
//! still costs one filtered outcome load, and there are K(K−1) of them.
//!
//! At K = 1000 that is fine, and `fanout`'s docs reason at that scale. At
//! K = 15,000 it is 2.25×10⁸ loads, and the load count alone decides feasibility.
//! Writing `f` for the fraction of pairs that survive screening, at an optimistic
//! 20 ms object-store round trip and 64-way parallelism:
//!
//! ```text
//!      f     surviving pairs    64-way wall clock
//!   100%          2.25e8            ~20 h        (before any decode)
//!    10%          2.25e7             ~2 h
//!     1%          2.25e6            ~12 min
//! ```
//!
//! No reader optimization removes the 2.25×10⁸ factor — pushing the id set down to
//! the reader makes each load *small*, which `fanout` already does, but there are
//! still that many of them. Only reducing the pair count moves this, and reducing
//! the pair count requires a decision made **before** the load. That decision is
//! what this module is.
//!
//! # The contract: comparisons, not work
//!
//! Modelled on `pheno-assoc`'s `CorrelationGate`, whose module doc states the
//! property that makes a preflight gate worth having: every statistic it reads is
//! already computed before the expensive step is entered, so consulting it costs
//! comparisons rather than work. A screen that had to read the outcome to decide
//! whether to read the outcome would be pointless, so the obligation is on
//! [`PairUnderScreen`]: it carries only values already in hand, and constructing
//! one must not perform I/O.
//!
//! That obligation has a corollary about *lookup* cost, which is easy to miss. The
//! trait-correlation term is one entry of `P`, and resolving a trait id to its
//! position in `P` by scanning is O(K) — O(K³) over all pairs, which at K = 15,000
//! is worse than the loads it was meant to avoid. [`TraitCorrelationIndex`] exists
//! to make that lookup O(1), built once per run.
//!
//! # Why the screen is disabled by default, and carries no default threshold
//!
//! A screen trades recall for cost, and the trade can only be settled by measuring
//! both arms on real data. `pheno-assoc` could: its gate was calibrated against
//! 6,411 pairs run *with and without* it, which is how it can state that gating on
//! the adjusted correlation lost 2 findings where gating on Fisher's p lost 152.
//!
//! This crate has not measured that trade. [`run_pairwise_mr`](crate::runner::run_pairwise_mr)
//! and [`GwasParquetSumstatSource`](empiroar_sumstats::GwasParquetSumstatSource)
//! exist, but no calibration has compared a screened arm with an unscreened one.
//! Inventing a threshold anyway is how this initiative
//! already shipped one unmeasured number that was wrong by two orders of magnitude
//! (see [`MrMethodParams::effective_max_network_traits`](crate::registry::MrMethodParams::effective_max_network_traits),
//! whose docs record the correction).
//!
//! So: [`ThresholdPairScreen::disabled`] is the default, every threshold is an
//! `Option` with no default value, and a screen with no threshold configured
//! declines nothing. The calibration path is to run with the screen enabled at a
//! threshold that declines nothing and record the statistics anyway — which is why
//! a verdict exists whenever the screen *ran*, not only when it declined.
//!
//! # Recording a decline: two modes, and why not one
//!
//! A declined pair must be accounted for — the crate-level "every variant is
//! accounted for" invariant extends to pairs, because a pair that is silently
//! absent from the results cannot be distinguished from one that was never
//! attempted. But recording *how* is a scale decision, not a taste one:
//!
//! - **Counts.** [`CausalErrorKind::ScreenedBeforeFitting`](crate::error::CausalErrorKind::ScreenedBeforeFitting)
//!   is `Disposition::Diagnostic`, and a diagnostic is counted by the run's error
//!   ledger *without* a result row. O(K) bookkeeping for O(K²) declines. This is
//!   the production mode.
//! - **Per pair.** One `mr_results` row per declined pair, carrying the term, the
//!   value, and the threshold, so the decision is auditable pair by pair. O(K²)
//!   rows — at K = 15,000 that is ~2.23×10⁸ rows of a 30-column schema written to
//!   record that nothing was worth computing, which spends what the screen saved.
//!   This is the calibration mode, for small K.
//!
//! `pheno-assoc` emits a `preflight_screened` row per declined pair unconditionally,
//! and that is right at its scale: ~6,411 screenable pairs per response slice, four
//! to five orders of magnitude below this. Following it here without the mode would
//! import a decision made for a different scale.
//!
//! Either way a declined pair emits **no `mr_instrument` rows at all**. That table
//! partitions on both trait ids
//! ([`mr_instrument::PARTITION_COLUMNS`](crate::results::mr_instrument::PARTITION_COLUMNS)),
//! so one row per decline would mean one Hive directory per decline — the write
//! amplification `pheno-assoc` already measured and fixed, arriving through the
//! module that exists to reduce work. Nothing per-variant is known about a declined
//! pair in any case: the pair was never harmonized.
//!
//! The modes themselves belong to the runner, which is what owns the ledger and the
//! writer. What belongs here is that a verdict carries everything either mode needs.
//!
//! # Why there is one screen and no chain
//!
//! One screen exists, so a chain would be a shape built for a population of one —
//! the same call [`crate::instruments`] makes for
//! [`PairInstrumentSelector`](crate::instruments::PairInstrumentSelector), and for
//! the same reason. Add one when there is a second screen to put in it. Multiple
//! *terms* within one screen are a different thing and are already supported.

use std::collections::HashMap;
use std::sync::Arc;

use crate::data::ExposureCandidates;
use crate::method::{assert_shareable, MethodIdentity};
use crate::network::TraitCorrelation;

/// Which statistic a screen term reads, what it is called, and which side of the
/// threshold declines.
///
/// An enum rather than a `&'static str` so the term set is closed: a new statistic
/// cannot be screened on without a name, a reader, and — the part a p-value-only
/// gate does not need — a *direction* appearing here.
///
/// # Why the direction lives on the term
///
/// `pheno-assoc`'s `GateTerm` needs no direction because all three of its terms are
/// p-values, so all three decline at or above their threshold and one shared
/// comparison covers them. Here the terms disagree: a trait correlation declines
/// when it is *below* a floor, while an outcome p-value would decline when *above* a
/// ceiling. A shared comparison would silently invert one of them, and an inverted
/// screen declines exactly the pairs it should keep. So each term owns its
/// comparison, and there is a test per term that the comparison runs the right way
/// round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScreenTerm {
    /// `|P[exposure, outcome]|` — how strongly the two traits correlate at all.
    ///
    /// The rationale, and its limit, both matter. A causal effect from exposure to
    /// outcome induces correlation between them, so near-zero correlation is weak
    /// evidence that there is nothing for MR to find. But `P` conflates genuine
    /// genetic correlation with the correlation induced by *overlapping samples*
    /// between the studies (see [`TraitCorrelation`]), so a large value is not
    /// evidence of causality — only a reason not to skip. And the converse fails
    /// outright when two causal pathways cancel: a real effect can sit at
    /// `rg ≈ 0`. This term is a cost control with real recall loss, which is why
    /// nothing here enables it by default.
    TraitCorrelation,
}

impl ScreenTerm {
    /// The name this term reports itself under, on a row or in a ledger.
    ///
    /// Matches the statistic rather than the configuration field, so a row
    /// explaining itself names the quantity a reader would go and check.
    pub const fn statistic_name(self) -> &'static str {
        match self {
            ScreenTerm::TraitCorrelation => "abs_trait_correlation",
        }
    }

    /// The comparison this term declines on, as it reads in a detail string.
    ///
    /// Rendered from here rather than written into the detail format, so the
    /// symbol cannot drift from [`ScreenTerm::declines`] — they would otherwise be
    /// two independent statements of one fact.
    pub const fn comparison_symbol(self) -> &'static str {
        match self {
            ScreenTerm::TraitCorrelation => "<",
        }
    }

    /// Whether this term alone declines the pair.
    ///
    /// Strict for [`ScreenTerm::TraitCorrelation`], which is what makes a floor of
    /// `0.0` the report-without-gating setting: no absolute correlation is below
    /// zero, so nothing is declined, and the statistic is still recorded. A
    /// non-strict comparison would instead decline every pair of an
    /// [`independent`](TraitCorrelation::independent) matrix, whose off-diagonal is
    /// exactly zero — turning the deliberate "assume no sample overlap"
    /// simplification into a run that fits nothing.
    pub fn declines(self, value: f64, threshold: f64) -> bool {
        match self {
            ScreenTerm::TraitCorrelation => value < threshold,
        }
    }
}

/// One term the screen actually consulted for a pair: the statistic it read, the
/// value it found, and the threshold it compared against.
///
/// The threshold travels with the value so a decline is self-describing — a
/// consumer can see why the decision went the way it did without reconstructing
/// the run's configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsultedScreenTerm {
    pub term: ScreenTerm,
    pub value: f64,
    pub threshold: f64,
}

impl ConsultedScreenTerm {
    /// Whether this term alone declines the pair, per its own direction.
    #[inline]
    pub fn declines(self) -> bool {
        self.term.declines(self.value, self.threshold)
    }
}

/// What the screen decided for one pair, and the term it decided from.
///
/// Present whenever the screen **ran**, not only when it declined: a pair the
/// screen passed still reports the statistic that cleared it, which is what lets a
/// run be configured to compute and report without gating in order to measure a
/// candidate threshold's real-data loss before enabling it. See this module's docs
/// on why that mode ships with the screen rather than after it.
///
/// [`Self::declines`] is derived from the consulted terms rather than stored
/// beside them, so no verdict can report a decision its own numbers contradict.
///
/// # Why the accessor is an iterator over one term
///
/// One term is implementable today, so one is stored — a fixed-size array of three
/// `Option`s would be a shape built for a population of one, and two of its slots
/// could not be exercised by any test. But [`Self::consulted`] returns an iterator
/// and [`Self::declines`] folds over it, so the second term arrives as a change to
/// this struct's storage and to nothing else.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairScreenVerdict {
    term: ConsultedScreenTerm,
}

impl PairScreenVerdict {
    /// The terms the screen consulted, in screen order.
    ///
    /// Non-empty by construction: a verdict exists only where a term had both a
    /// threshold and a value, which is what stops [`Self::declines`] from
    /// vacuously declining a pair the screen knows nothing about.
    pub fn consulted(&self) -> impl Iterator<Item = ConsultedScreenTerm> + '_ {
        std::iter::once(self.term)
    }

    /// Whether the screen declines this pair.
    ///
    /// **OR semantics**: the pair is fitted when *any* consulted term is on the
    /// keep side of its threshold, and declined only when every one of them agrees
    /// there is nothing to find. A term whose statistic was unavailable is not
    /// consulted at all, so it neither declines nor rescues — it does not vote.
    pub fn declines(&self) -> bool {
        self.consulted().all(ConsultedScreenTerm::declines)
    }

    /// Human-readable justification for a **declined** pair, listing every term
    /// consulted with the comparison it made. `None` when the pair was not
    /// declined.
    ///
    /// `Option` rather than an infallible `String` because the rendered text ends
    /// in a claim — that the outcome was not loaded — which is false for a pair the
    /// screen passed. A method that can render a false statement about a row is one
    /// a caller eventually renders. The calibration mode, which records statistics
    /// for passed pairs too, reads [`Self::consulted`] instead: that is the
    /// unconditional accessor, and it makes no claim about what followed.
    ///
    /// Written from the verdict rather than from the screen's configuration, so it
    /// records what was consulted for *this* pair: a configured term whose
    /// statistic was unavailable is absent here, which is the difference between
    /// "the traits do not correlate" and "there was no correlation to read".
    pub fn decline_detail(&self) -> Option<String> {
        if !self.declines() {
            return None;
        }
        let mut detail = String::new();
        for (i, consulted) in self.consulted().enumerate() {
            if i > 0 {
                detail.push_str(", ");
            }
            detail.push_str(&format!(
                "{} = {:.4} {} {:.4}",
                consulted.term.statistic_name(),
                consulted.value,
                consulted.term.comparison_symbol(),
                consulted.threshold
            ));
        }
        detail.push_str(", so the outcome was not loaded");
        Some(detail)
    }
}

/// `P` plus the id→position map needed to read one entry in constant time.
///
/// Built once per run and consulted per pair, which is the whole reason it exists.
/// [`TraitCorrelation`] can already answer [`TraitCorrelation::get`] by position,
/// but the screen has trait *ids*, and resolving an id by scanning `trait_ids` is
/// O(K) per lookup — O(K³) across all pairs. At K = 15,000 that is ~3×10¹² string
/// comparisons, comfortably worse than the outcome loads the screen exists to
/// avoid. Indexing once makes it O(K) to build and O(1) per pair.
///
/// A duplicated trait id resolves to its **first** position, matching
/// `resolve_indices`. Nothing here rejects a duplicate: `P` is validated as a
/// correlation matrix, not as a unique index, and rejecting one would be a
/// contract change to [`TraitCorrelation`] rather than a decision this type is in
/// a position to make.
#[derive(Debug)]
pub struct TraitCorrelationIndex<'a> {
    matrix: &'a TraitCorrelation,
    positions: HashMap<&'a str, usize>,
}

/// Built once per run and read by every exposure's task. See [`assert_shareable`].
const _: () = assert_shareable::<TraitCorrelationIndex<'static>>();

impl<'a> TraitCorrelationIndex<'a> {
    pub fn new(matrix: &'a TraitCorrelation) -> Self {
        let mut positions: HashMap<&'a str, usize> = HashMap::with_capacity(matrix.n_traits());
        for (index, id) in matrix.trait_ids().iter().enumerate() {
            positions.entry(&**id).or_insert(index);
        }
        TraitCorrelationIndex { matrix, positions }
    }

    pub fn n_traits(&self) -> usize {
        self.matrix.n_traits()
    }

    /// The correlation between two traits, `None` when either is absent from `P`.
    ///
    /// Signed, faithful to `P`. Taking the absolute value is
    /// [`PairUnderScreen::new`]'s job and happens in exactly one place, so no
    /// caller can get the polarity wrong — see that constructor for why.
    ///
    /// `None` rather than an error, and rather than a default: a trait `P` does not
    /// cover is a trait the screen cannot judge, and the safe direction for
    /// something unjudgeable is to fit the pair rather than to skip it. An error
    /// would instead fail the run over a matrix that is merely incomplete, which is
    /// a legitimate input when `P` was estimated over a subset of the trait panel.
    pub fn correlation_for(&self, trait_a: &str, trait_b: &str) -> Option<f64> {
        let i = *self.positions.get(trait_a)?;
        let j = *self.positions.get(trait_b)?;
        Some(self.matrix.get(i, j))
    }
}

/// Everything a screen may read about one pair, all of it already in hand.
///
/// A value object rather than a parameter list, for two reasons. The first is the
/// one `GateStatistics` gives: statistics are interchangeable at the type level and
/// transposing two of them is silent. The second is specific to this seam — the two
/// trait ids are *both* `&str`, so a bare parameter pair would let an exposure and an
/// outcome swap with no complaint and screen every pair in the wrong direction. Here
/// the exposure arrives as a typed [`ExposureCandidates`] and only the outcome is a
/// string, so the swap does not typecheck.
///
/// Constructing one must not perform I/O — that is the contract this module's docs
/// state, and it is what makes consulting the screen cheaper than the load it
/// might avoid.
///
/// # What is deliberately absent
///
/// The exposure-side [`InstrumentMask`](crate::data::InstrumentMask) from
/// [`SelectorChain::apply`](crate::instruments::SelectorChain::apply). A term
/// reading the surviving candidates is the natural second term — the outcome's
/// p-values at exactly those variants, from the discovery scan `fanout` already
/// does per trait — but that needs a per-trait signal index, which needs a concrete
/// reader that does not exist yet. Carrying the mask now would add a parameter no
/// implementable term reads, and whose correct semantics (survivors, never the raw
/// candidate set) could not be tested for lack of a consumer.
///
/// It costs nothing to defer, which is the point of the value object: a field added
/// here changes this struct's constructor and no trait signature.
#[derive(Debug, Clone, Copy)]
pub struct PairUnderScreen<'a> {
    exposure: ExposureCandidates<'a>,
    outcome_id: &'a str,
    abs_trait_correlation: Option<f64>,
}

impl<'a> PairUnderScreen<'a> {
    /// Bundle one pair's screenable facts.
    ///
    /// `trait_correlation` is the **signed** entry of `P`, as
    /// [`TraitCorrelationIndex::correlation_for`] returns it, and is stored as its
    /// absolute value here.
    ///
    /// Both halves of that matter. Absolute, because a strongly *negative* genetic
    /// correlation is exactly as much reason to fit a pair as a positive one, and a
    /// screen comparing a signed value against a floor would decline every
    /// negatively-correlated pair — the strongest candidates, silently. And in
    /// *one* place, because the alternative is every caller remembering to call
    /// `.abs()`, which is the kind of obligation this crate keeps finding dropped.
    /// The consequence worth knowing: the value a verdict reports is `|P|`, so a
    /// recorded decline's numbers imply its own verdict directly.
    pub fn new(
        exposure: ExposureCandidates<'a>,
        outcome_id: &'a str,
        trait_correlation: Option<f64>,
    ) -> Self {
        PairUnderScreen {
            exposure,
            outcome_id,
            abs_trait_correlation: trait_correlation.map(f64::abs),
        }
    }

    pub fn exposure(&self) -> ExposureCandidates<'a> {
        self.exposure
    }

    pub fn exposure_id(&self) -> &'a Arc<str> {
        self.exposure.exposure_id()
    }

    pub fn outcome_id(&self) -> &'a str {
        self.outcome_id
    }

    /// `|P[exposure, outcome]|`, `None` when `P` does not cover both traits.
    pub fn abs_trait_correlation(&self) -> Option<f64> {
        self.abs_trait_correlation
    }
}

/// Decides whether a pair is worth an outcome load, from data already in hand.
///
/// Consulted **before** [`SumstatSource::load`](empiroar_sumstats::SumstatSource::load)
/// for the outcome side — that placement is the entire value of the seam, and
/// [`crate::fanout`]'s intended loop shows where it sits.
///
/// A trait rather than a concrete type because there is more than one honest way to
/// decline a pair: on trait correlation (implemented here), on the outcome's own
/// signal at the exposure's instruments once a reader can supply it, or on an
/// explicit caller-supplied pair list, which is a screen whose statistic is
/// membership. Implementors get [`MethodIdentity`] for their name and LD
/// requirement.
pub trait PairScreen: MethodIdentity {
    /// The verdict for one pair, or `None` when no configured term had a value.
    ///
    /// `None` means *nothing to judge on*, and the caller fits the pair. Returning
    /// an empty verdict instead would let [`PairScreenVerdict::declines`] answer
    /// `true` vacuously — `all` over an empty set — and silently decline every pair
    /// of a run whose statistics were unavailable. That failure would look exactly
    /// like a screen working extremely well, which is why the emptiness is
    /// unrepresentable rather than merely avoided.
    ///
    /// Infallible on purpose: `Option` rather than `Result` is what holds the
    /// module's "comparisons, not work" contract at the type level. An
    /// implementation reading values already in hand has nothing to fail at, and
    /// one that wanted a `Result` would be one doing I/O — which is the thing this
    /// seam exists to avoid, arriving inside the check meant to avoid it.
    fn verdict(&self, pair: PairUnderScreen<'_>) -> Option<PairScreenVerdict>;
}

/// Declines a pair when every configured statistic is on the far side of its
/// threshold.
///
/// A `Copy` value object holding one threshold per term, resolved once per run and
/// consulted per pair, following `pheno-assoc`'s `CorrelationGate`. Thresholds live
/// here rather than on [`MrMethodParams`](crate::registry::MrMethodParams) because a
/// screen is not a method: it has no estimate, no diagnostics, and no result row of
/// its own, and the run configuration is what will hold it.
///
/// [`ThresholdPairScreen::disabled`] is the default. See this module's docs for why
/// no threshold has a default value.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ThresholdPairScreen {
    /// Decline when `|P|` is strictly below this floor; `None` disables the term.
    trait_correlation_floor: Option<f64>,
}

impl ThresholdPairScreen {
    /// A screen reading whichever terms were given a threshold.
    ///
    /// Takes every threshold at once rather than offering per-term builders,
    /// because a screen's behaviour is a property of the whole term set — OR over
    /// the configured terms — so a half-built screen is not a meaningful
    /// intermediate state.
    pub const fn new(trait_correlation_floor: Option<f64>) -> Self {
        ThresholdPairScreen {
            trait_correlation_floor,
        }
    }

    /// A screen that declines nothing, i.e. every term disabled. The default, and
    /// what a run that did not ask for a screen uses.
    pub const fn disabled() -> Self {
        ThresholdPairScreen::new(None)
    }

    /// Whether any term is configured. A disabled screen still costs one call per
    /// pair, so a runner may want to skip consulting it entirely.
    pub const fn is_enabled(&self) -> bool {
        self.trait_correlation_floor.is_some()
    }

    /// The floor this screen gates on, for a run's metadata.
    ///
    /// Read off the *built* screen rather than off the configuration that built it, so
    /// a sidecar reports what actually gated. A configured floor the config rejected
    /// never reaches this type, so it reads as `None` here — which is the honest
    /// answer, and why the run metadata carries the rejection as a separate flag
    /// rather than leaving an operator to compare two numbers.
    pub const fn trait_correlation_floor(&self) -> Option<f64> {
        self.trait_correlation_floor
    }
}

impl MethodIdentity for ThresholdPairScreen {
    fn method_id(&self) -> &'static str {
        "threshold_pair_screen"
    }
}

impl PairScreen for ThresholdPairScreen {
    fn verdict(&self, pair: PairUnderScreen<'_>) -> Option<PairScreenVerdict> {
        // One term today. When the second lands, this becomes a fold that collects
        // every (threshold, value) pair that was available — see the note on
        // `PairScreenVerdict` about which storage changes and which API does not.
        let threshold = self.trait_correlation_floor?;
        let value = pair.abs_trait_correlation()?;
        Some(PairScreenVerdict {
            term: ConsultedScreenTerm {
                term: ScreenTerm::TraitCorrelation,
                value,
                threshold,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fanout::ExposureWorkUnit;
    use empiroar_sumstats::{
        Allele, AllelePair, EffectOrientation, SumstatError, SumstatRow, SumstatSource, TestType,
        VariantFilter, VariantPValue,
    };
    use ndarray::array;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn ids(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|n| Arc::from(*n)).collect()
    }

    fn row(variant_id: &str, position: u32) -> SumstatRow {
        SumstatRow {
            variant_id: Arc::from(variant_id),
            chrom: Arc::from("1"),
            position,
            alleles: AllelePair::new(Allele::new("A"), Allele::new("G")),
            effect_orientation: Some(EffectOrientation::Alt),
            beta: 0.2,
            se: 0.02,
            p_value: 1e-12,
            eaf: Some(0.3),
            n_samples: 10_000,
            n_cases: None,
            n_controls: None,
            test_type: TestType::LinearRegression,
        }
    }

    fn unit(exposure_id: &str) -> ExposureWorkUnit {
        ExposureWorkUnit::new(
            Arc::from(exposure_id),
            vec![row("a", 100), row("b", 200)],
            None,
        )
        .expect("valid unit")
    }

    /// `P` over three traits: `ldl` correlates strongly with `cad`, negatively but
    /// just as strongly with `hdl`, and there is no `stroke` column at all.
    fn correlation() -> TraitCorrelation {
        TraitCorrelation::new(
            ids(&["ldl", "cad", "hdl"]),
            array![[1.0, 0.6, -0.6], [0.6, 1.0, 0.1], [-0.6, 0.1, 1.0]],
        )
        .expect("valid correlation matrix")
    }

    /// Bundles a pair the way a runner would: resolve `P` through the index, hand
    /// the screen the exposure view and the outcome's id.
    fn pair<'a>(
        unit: &'a ExposureWorkUnit,
        outcome_id: &'a str,
        index: &TraitCorrelationIndex<'_>,
    ) -> PairUnderScreen<'a> {
        let r = index.correlation_for(unit.exposure_id(), outcome_id);
        PairUnderScreen::new(unit.candidate_view(), outcome_id, r)
    }

    // ---- the terms -------------------------------------------------------

    /// The polarity test, per term. A correlation term declines what is *below* its
    /// floor, unlike every p-value term in the workspace, which declines what is
    /// above. Inverting this comparison declines exactly the pairs worth fitting,
    /// and every other assertion about a verdict would still pass.
    #[test]
    fn the_trait_correlation_term_declines_below_its_floor_and_not_above() {
        let term = ScreenTerm::TraitCorrelation;
        assert!(term.declines(0.01, 0.05), "below the floor declines");
        assert!(!term.declines(0.60, 0.05), "above the floor is fitted");
    }

    /// A floor of zero is the report-without-gating setting: the statistic is read
    /// and recorded, and nothing is declined. This is what makes a calibration run
    /// possible before a threshold has been chosen, so it is a property rather than
    /// an accident of the comparison.
    ///
    /// It is also why the comparison is strict. An `independent` matrix has an
    /// off-diagonal of exactly zero, so a non-strict comparison at a zero floor
    /// would decline every pair of a run that opted into assuming no sample
    /// overlap — a configuration turning into a run that fits nothing.
    #[test]
    fn a_zero_floor_records_the_statistic_and_declines_nothing() {
        let independent = TraitCorrelation::independent(ids(&["ldl", "cad"]));
        let index = TraitCorrelationIndex::new(&independent);
        let unit = unit("ldl");
        let screen = ThresholdPairScreen::new(Some(0.0));

        let verdict = screen
            .verdict(pair(&unit, "cad", &index))
            .expect("the term had a value, so the screen ran");
        assert!(!verdict.declines(), "nothing is below a floor of zero");
        assert_eq!(verdict.consulted().count(), 1, "and it was still recorded");
    }

    // ---- the verdict -----------------------------------------------------

    #[test]
    fn a_pair_whose_traits_barely_correlate_is_declined() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);
        let unit = unit("cad");
        let screen = ThresholdPairScreen::new(Some(0.2));

        // P[cad, hdl] = 0.1, below the floor.
        let verdict = screen
            .verdict(pair(&unit, "hdl", &index))
            .expect("the screen ran");
        assert!(verdict.declines());
        let detail = verdict
            .decline_detail()
            .expect("a declined pair has detail");
        assert!(detail.contains("abs_trait_correlation"), "{detail}");
        assert!(
            detail.contains("0.1000 < 0.2000"),
            "the detail carries both numbers that drove the decision: {detail}"
        );
    }

    /// A passed pair has no decline detail, because the rendered text ends in a
    /// claim — that the outcome was not loaded — which would be false for it. The
    /// statistics are still readable through `consulted`, which is what the
    /// report-without-gating mode records.
    #[test]
    fn a_pair_that_was_not_declined_has_no_decline_detail() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);
        let unit = unit("ldl");
        let verdict = ThresholdPairScreen::new(Some(0.2))
            .verdict(pair(&unit, "cad", &index))
            .expect("the screen ran");

        assert!(!verdict.declines());
        assert!(verdict.decline_detail().is_none());
        assert_eq!(
            verdict.consulted().next().expect("one term").value,
            0.6,
            "the statistic is still recorded for a pair that passed"
        );
    }

    /// A non-finite statistic must not decline. `TraitCorrelation` validates its own
    /// off-diagonal finiteness, so this cannot arrive from a valid `P` — but
    /// [`PairUnderScreen::new`] is public and takes a bare `f64`, and the failure
    /// direction matters: `NaN < threshold` is `false`, so an unusable statistic
    /// fits the pair rather than silently excluding it. Pinned because a comparison
    /// rewritten as `!(value >= threshold)` would invert exactly this case and
    /// nothing else.
    #[test]
    fn a_non_finite_statistic_does_not_decline() {
        let unit = unit("ldl");
        let under_screen = PairUnderScreen::new(unit.candidate_view(), "cad", Some(f64::NAN));
        let verdict = ThresholdPairScreen::new(Some(0.2))
            .verdict(under_screen)
            .expect("a value was present, so the term was consulted");

        assert!(
            !verdict.declines(),
            "an unusable statistic is not evidence that there is nothing to find"
        );
        assert!(verdict.decline_detail().is_none());
    }

    #[test]
    fn a_pair_whose_traits_correlate_is_fitted() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);
        let unit = unit("ldl");
        let screen = ThresholdPairScreen::new(Some(0.2));

        // P[ldl, cad] = 0.6.
        let verdict = screen
            .verdict(pair(&unit, "cad", &index))
            .expect("the screen ran");
        assert!(!verdict.declines());
    }

    /// A strong *negative* genetic correlation is as much reason to fit as a
    /// positive one, so the term is on `|P|`. Without the absolute value this pair
    /// is declined by every floor above -0.6, which is every floor a caller would
    /// ever set — and it is the pairs with the strongest evidence that vanish.
    #[test]
    fn a_strongly_negative_correlation_is_fitted_not_declined() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);
        let unit = unit("ldl");
        let screen = ThresholdPairScreen::new(Some(0.2));

        // P[ldl, hdl] = -0.6.
        let verdict = screen
            .verdict(pair(&unit, "hdl", &index))
            .expect("the screen ran");
        assert!(!verdict.declines(), "|-0.6| is well above the floor");
        assert_eq!(
            verdict.consulted().next().expect("one term").value,
            0.6,
            "and the recorded value is the one that was compared"
        );
    }

    /// A verdict's `declines` is folded from its own terms, so a recorded decline
    /// can always be re-derived from the numbers on the row. Asserted directly
    /// because the alternative — a stored `bool` set beside the terms — is the
    /// shape that lets a row contradict itself.
    #[test]
    fn a_verdict_agrees_with_the_numbers_it_carries() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);
        let screen = ThresholdPairScreen::new(Some(0.2));

        for (exposure, outcome) in [("cad", "hdl"), ("ldl", "cad")] {
            let unit = unit(exposure);
            let verdict = screen
                .verdict(pair(&unit, outcome, &index))
                .expect("the screen ran");
            let consulted = verdict.consulted().next().expect("one term");
            assert_eq!(
                verdict.declines(),
                consulted.value < consulted.threshold,
                "{exposure} -> {outcome}"
            );
        }
    }

    // ---- what cannot be judged is not declined ---------------------------

    /// The property that keeps a screen from declining a whole run on missing
    /// inputs: with no term configured there is nothing to judge on, so there is no
    /// verdict, and the caller fits the pair. If this returned an empty verdict
    /// instead, `declines()` would be `all` over an empty set — `true` — and the
    /// run would skip every pair while looking like a screen working perfectly.
    #[test]
    fn a_disabled_screen_returns_no_verdict_and_declines_nothing() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);
        let unit = unit("ldl");
        let screen = ThresholdPairScreen::disabled();

        assert!(!screen.is_enabled());
        assert!(screen.verdict(pair(&unit, "cad", &index)).is_none());
        assert_eq!(
            ThresholdPairScreen::default(),
            ThresholdPairScreen::disabled(),
            "disabled is the default, so an unconfigured run declines nothing"
        );
    }

    /// A configured term whose statistic is unavailable does not vote, and with no
    /// other term there is no verdict. So an incomplete `P` costs recall, never
    /// silent exclusion — which is the safe direction for a trait the screen cannot
    /// judge.
    #[test]
    fn a_trait_absent_from_p_yields_no_verdict() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);
        let unit = unit("ldl");
        let screen = ThresholdPairScreen::new(Some(0.9));

        assert!(
            index.correlation_for("ldl", "stroke").is_none(),
            "stroke is not a column of P"
        );
        assert!(
            screen.verdict(pair(&unit, "stroke", &index)).is_none(),
            "an unjudgeable pair is fitted, not declined"
        );
    }

    // ---- the index -------------------------------------------------------

    #[test]
    fn the_index_resolves_both_directions_and_reports_absence() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);

        assert_eq!(index.n_traits(), 3);
        assert_eq!(index.correlation_for("ldl", "cad"), Some(0.6));
        assert_eq!(
            index.correlation_for("cad", "ldl"),
            Some(0.6),
            "P is symmetric, so the index must be too"
        );
        assert_eq!(index.correlation_for("ldl", "hdl"), Some(-0.6));
        assert_eq!(index.correlation_for("ldl", "stroke"), None);
        assert_eq!(index.correlation_for("stroke", "ldl"), None);
    }

    /// The index returns `P` signed, and the absolute value is taken in exactly one
    /// place. Pinned because the two are easy to conflate, and conflating them
    /// either loses the sign a future term might want or applies `.abs()` twice.
    #[test]
    fn the_index_is_signed_and_the_pair_is_absolute() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);
        let unit = unit("ldl");

        assert_eq!(index.correlation_for("ldl", "hdl"), Some(-0.6));
        assert_eq!(
            pair(&unit, "hdl", &index).abs_trait_correlation(),
            Some(0.6)
        );
    }

    // ---- the placement, which is the whole point -------------------------

    /// Counts outcome loads, so the test below can assert on work not done rather
    /// than on a verdict in isolation.
    ///
    /// The counter is an `AtomicUsize` because [`SumstatSource`] is `Send + Sync` —
    /// the runner shares sources across per-exposure tasks — and a `Cell` would not
    /// satisfy that without an `unsafe impl`. A relaxed atomic is the honest way to
    /// count from a `&self` method that the trait's own bounds say may be shared.
    struct CountingSource {
        trait_id: Arc<str>,
        loads: AtomicUsize,
    }

    impl CountingSource {
        fn new(trait_id: &str) -> Self {
            CountingSource {
                trait_id: Arc::from(trait_id),
                loads: AtomicUsize::new(0),
            }
        }

        fn loads(&self) -> usize {
            self.loads.load(Ordering::Relaxed)
        }
    }

    impl SumstatSource for CountingSource {
        fn trait_id(&self) -> &str {
            &self.trait_id
        }

        fn load(&self, _filter: &VariantFilter) -> Result<Vec<SumstatRow>, SumstatError> {
            self.loads.fetch_add(1, Ordering::Relaxed);
            Ok(vec![row("a", 100), row("b", 200)])
        }

        fn scan(&self, _filter: &VariantFilter) -> Result<Vec<VariantPValue>, SumstatError> {
            Ok(Vec::new())
        }
    }

    /// The screen's entire claim, as an executable statement: a declined pair costs no
    /// outcome load. This mirrors `fanout`'s intended loop — screen, then load —
    /// and asserts on the load counter rather than on the verdict, because the
    /// verdict being right is worth nothing if the caller has already paid.
    ///
    /// Moving the screen below the load, or dropping the `continue`, leaves every
    /// other test in this module passing.
    #[test]
    fn a_declined_pair_costs_no_outcome_load_and_a_fitted_one_costs_exactly_one() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);
        let screen = ThresholdPairScreen::new(Some(0.2));
        let unit = unit("cad");

        // P[cad, hdl] = 0.1 (declined); P[cad, ldl] = 0.6 (fitted).
        let outcomes = [CountingSource::new("hdl"), CountingSource::new("ldl")];

        for outcome in &outcomes {
            let under_screen = pair(&unit, outcome.trait_id(), &index);
            if let Some(verdict) = screen.verdict(under_screen) {
                if verdict.declines() {
                    continue;
                }
            }
            outcome
                .load(unit.outcome_filter())
                .expect("the outcome loads");
        }

        assert_eq!(outcomes[0].loads(), 0, "hdl was declined before the load");
        assert_eq!(outcomes[1].loads(), 1, "ldl was fitted, and loaded once");
    }

    /// A disabled screen must not change what a run computes — it declines nothing,
    /// so every pair still loads. The complement of the test above: together they
    /// pin that the screen's only effect is on declined pairs.
    #[test]
    fn a_disabled_screen_leaves_every_pair_loading() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);
        let screen = ThresholdPairScreen::disabled();
        let unit = unit("cad");
        let outcome = CountingSource::new("hdl");

        let under_screen = pair(&unit, outcome.trait_id(), &index);
        let declined = screen
            .verdict(under_screen)
            .map(|v| v.declines())
            .unwrap_or(false);
        if !declined {
            outcome.load(unit.outcome_filter()).expect("loads");
        }

        assert_eq!(outcome.loads(), 1);
    }

    #[test]
    fn a_screen_reports_its_identity() {
        assert_eq!(
            ThresholdPairScreen::disabled().method_id(),
            "threshold_pair_screen"
        );
        assert!(
            !ThresholdPairScreen::disabled().requires_ld(),
            "no term reads the LD matrix"
        );
    }

    /// The exposure arrives typed and the outcome as a string, so the two trait ids
    /// cannot be transposed at the call site. Pinned so that "widen this to two
    /// `&str`s for symmetry" fails a test rather than looking tidier.
    #[test]
    fn the_pair_keeps_the_two_trait_ids_distinguishable() {
        let p = correlation();
        let index = TraitCorrelationIndex::new(&p);
        let unit = unit("ldl");
        let under_screen = pair(&unit, "cad", &index);

        assert_eq!(&**under_screen.exposure_id(), "ldl");
        assert_eq!(under_screen.outcome_id(), "cad");
        assert_eq!(
            under_screen.exposure().n_candidates(),
            2,
            "the exposure side is the view, not a bare id"
        );
    }
}
