//! The preflight gate that decides whether a pair's regression is worth running.
//!
//! One [`CorrelationGate`] owns a threshold per statistic and the decision made
//! from them. Every statistic it reads is already computed before the regression
//! is entered — the correlation bundle from `crate::correlation` and, for a
//! binary-on-binary pair, the 2x2 cross-tab's Fisher p — so consulting the gate
//! costs comparisons rather than work.
//!
//! # Why the gate reads the adjusted correlation
//!
//! The gate this replaced read the *unadjusted* 2x2 alone while the fit it gated
//! was *covariate-adjusted*. Under confounding those disagree, so a pair whose
//! marginal table is genuinely null can have a highly significant adjusted fit,
//! and gating on the marginal statistic discards it. Measured on a large biobank-scale binary-trait
//! matrix, on the 6,411 screenable pairs of one response slice (2,436 findings at
//! `p < 0.05`), against the unscreened arm as truth:
//!
//! | statistic | Spearman rho vs the logistic `p` it gates |
//! |---|---|
//! | `p_adjusted` | **0.9930** |
//! | `p_unadjusted` | 0.9049 |
//! | `fisher_p` | 0.8845 |
//!
//! At a matched 3,564 declines, gating on `fisher_p` lost 152 findings (worst
//! `p = 1.33e-10`) where gating on `p_adjusted` lost 2 (worst `p = 3.26e-02`). Of
//! the 736 pairs the Fisher gate declined that an adjusted gate keeps, 152 are
//! findings; of the 156 an adjusted gate declines that Fisher keeps, **none** are.
//!
//! # Why p-values rather than `|r|`
//!
//! A fixed `|r|` cut means different evidence per pair once cohort sizes differ,
//! and they do: complete-case `n` spans 55k-443k on this matrix (8x). Measured,
//! the p-value gate declines strictly more at zero loss (`p_adjusted` 3,469 vs
//! `|r_adjusted|` 3,219).

use crate::correlation::CorrelationBundle;

/// The statistics a [`CorrelationGate`] can read for one pair, each `None` when
/// unavailable for that pair.
///
/// A named value object rather than three positional `Option<f64>`s because the
/// three are interchangeable at the type level and transposing two of them is
/// silent — it would gate on the wrong statistic at the wrong threshold, and the
/// row would still look well-formed.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GateStatistics {
    /// Covariate-adjusted (partial) correlation p.
    ///
    /// `None` on a covariate-free run, where there is nothing to adjust for, and
    /// on a pair whose residuals collapsed. Deliberately sourced from
    /// `AdjustedCorrelation::covariate_adjusted_stat` rather than `stat()`: the
    /// latter also yields the intercept-only case, whose value *is* the marginal
    /// Pearson result, which would make this term a second reading of
    /// [`Self::unadjusted_p`] under an adjusted name.
    pub adjusted_p: Option<f64>,
    /// Unadjusted Pearson correlation p. Needs only the raw cohort vectors, so it
    /// is present for effectively every pair that clears the minimum cohort size.
    pub unadjusted_p: Option<f64>,
    /// Two-sided Fisher's exact p on the pair's 2x2 cross-tab.
    ///
    /// `None` when either axis is quantitative (no table exists) and when the
    /// table is separated or has an empty margin — those pairs are claimed by
    /// stronger verdicts before the gate is consulted, and their Fisher p is
    /// bimodal or exactly 1.0 and says nothing estimable either way.
    pub fisher_p: Option<f64>,
}

impl GateStatistics {
    /// Read the correlation terms off the bundle the pair fit already computed.
    ///
    /// `fisher_p` is supplied separately because it comes from the cross-tab
    /// rather than the bundle, and is absent for every pair that is not
    /// binary-on-binary.
    ///
    /// An `Err` bundle (not even the unadjusted Pearson could be produced) yields
    /// both correlation terms `None`, which the gate treats as nothing to judge on
    /// rather than as agreement.
    #[inline]
    pub fn from_bundle(
        bundle: Result<&CorrelationBundle, &empiroar_regression::RegressionError>,
        fisher_p: Option<f64>,
    ) -> Self {
        let Ok(bundle) = bundle else {
            return Self {
                fisher_p,
                ..Self::default()
            };
        };
        Self {
            adjusted_p: bundle
                .adjusted
                .covariate_adjusted_stat()
                .map(|adj| adj.p_value),
            unadjusted_p: Some(bundle.unadjusted.p_value),
            fisher_p,
        }
    }
}

/// Which statistic a gate term reads, and what it is called on a row.
///
/// An enum rather than a `&'static str` so the term set is closed: a new
/// statistic cannot be added to [`CorrelationGate`] without a name and a reader
/// appearing here, and the `error_details` format cannot drift from the field it
/// describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateTerm {
    AdjustedP,
    UnadjustedP,
    FisherP,
}

impl GateTerm {
    /// The result column this term reads, as it appears in `error_details`. Equal
    /// to the column name so a row explaining itself names something the reader
    /// can look up on that same row.
    #[inline]
    pub const fn column_name(self) -> &'static str {
        match self {
            GateTerm::AdjustedP => "p_adjusted",
            GateTerm::UnadjustedP => "p_unadjusted",
            GateTerm::FisherP => "fisher_p",
        }
    }

    /// This term's statistic for a pair, or `None` when unavailable.
    #[inline]
    const fn value(self, stats: &GateStatistics) -> Option<f64> {
        match self {
            GateTerm::AdjustedP => stats.adjusted_p,
            GateTerm::UnadjustedP => stats.unadjusted_p,
            GateTerm::FisherP => stats.fisher_p,
        }
    }
}

/// One term the gate actually consulted for a pair: the statistic it read, the
/// value it found, and the threshold it compared against.
///
/// The threshold travels with the value so a row is self-describing. A consumer
/// reading `p_adjusted = 0.42` cannot otherwise tell whether the run gated at
/// 0.10 or 0.50, and therefore cannot tell whether the row beside it was declined
/// for the reason it appears to have been.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsultedTerm {
    pub term: GateTerm,
    pub value: f64,
    pub threshold: f64,
}

impl ConsultedTerm {
    /// Whether this term alone would decline the pair.
    ///
    /// `>=` rather than `>`: the documented contract is "skip the fit when the
    /// statistic is at or above the threshold", which is what makes `1.0` the
    /// compute-and-report-without-gating setting — every non-degenerate statistic
    /// is strictly below 1.0, while an exactly-null one sits at it.
    #[inline]
    fn declines(self) -> bool {
        self.value >= self.threshold
    }
}

/// The maximum number of terms a gate can consult, i.e. the number of
/// [`GateTerm`] variants. Fixed so a verdict is `Copy` and allocates nothing on
/// the per-pair path.
const MAX_TERMS: usize = 3;

/// What the gate decided for one pair, and the terms it decided from.
///
/// Present whenever the gate **ran**, not only when it declined: a pair the gate
/// passed still reports the statistics that cleared it, which is what lets a run
/// be configured to compute and report without gating anything (every threshold
/// at `1.0`) in order to measure a candidate gate's real-data loss before
/// enabling it.
///
/// [`Self::declines`] is derived from the terms rather than stored beside them, so
/// no verdict can report a decision its own numbers contradict.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrelationGateVerdict {
    terms: [Option<ConsultedTerm>; MAX_TERMS],
}

impl CorrelationGateVerdict {
    /// The terms the gate consulted, in gate order.
    #[inline]
    pub fn consulted(&self) -> impl Iterator<Item = ConsultedTerm> + '_ {
        self.terms.iter().copied().flatten()
    }

    /// Whether the gate declines this pair.
    ///
    /// **OR semantics**: the pair is fitted when *any* consulted term is below its
    /// threshold, and declined only when every one of them agrees there is nothing
    /// to find. A term whose statistic was unavailable is not in `terms` at all, so
    /// it neither declines nor rescues — it simply does not vote.
    ///
    /// The `all` is over a non-empty set by construction ([`CorrelationGate::verdict`]
    /// returns `None` rather than an empty verdict), so this cannot vacuously
    /// decline a pair it knows nothing about.
    #[inline]
    pub fn declines(&self) -> bool {
        self.consulted().all(ConsultedTerm::declines)
    }

    /// The `fisher_p` this pair's gate read, if it read one.
    ///
    /// Reported separately because `fisher_p` is a result column in its own right;
    /// the other two terms already have columns populated from the correlation
    /// bundle.
    #[inline]
    pub fn fisher_p(&self) -> Option<f64> {
        self.consulted()
            .find(|c| c.term == GateTerm::FisherP)
            .map(|c| c.value)
    }

    /// Human-readable justification for a declined pair, listing every term that
    /// agreed and the threshold it cleared.
    ///
    /// Written from the verdict rather than from the gate config so the row
    /// records what was actually consulted for *this* pair: a configured term
    /// whose statistic was unavailable is absent here, which is the difference
    /// between "the adjusted correlation said nothing to find" and "there was no
    /// adjusted correlation".
    pub fn decline_detail(&self) -> String {
        let mut detail = String::from("no association in ");
        for (i, consulted) in self.consulted().enumerate() {
            if i > 0 {
                detail.push_str(", ");
            }
            detail.push_str(&format!(
                "{} = {:.6e} >= {:.6e}",
                consulted.term.column_name(),
                consulted.value,
                consulted.threshold
            ));
        }
        detail.push_str(", so the regression was skipped");
        detail
    }
}

/// Per-statistic thresholds for the preflight gate, and the decline decision made
/// from them.
///
/// A `Copy` value object resolved once per run and consulted per pair, following
/// the `CovariateSelection` idiom in `pair_fitter`: the thresholds and the
/// decision they imply live on one type, rather than three loose `Option<f64>`s
/// threaded to a call site that reconstructs the policy.
///
/// # Why per-term thresholds rather than one shared value
///
/// The terms are not comparable statistics measured on one scale — they are three
/// different tests with different power on the same pair — so one number could not
/// mean the same thing to each. Separate thresholds also make "adjusted only" and
/// "all three" a configuration rather than a code change, which is what let the
/// A/B settle their trade-off: on the measured slice the extra terms cost declines
/// and bought no recall (max declines at zero loss: adjusted-only 3,474 vs
/// three-way 3,139), while on a covariate-free run the adjusted term is absent for
/// every pair and only the other two can gate at all.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CorrelationGate {
    /// Decline threshold for the covariate-adjusted correlation p; `None`
    /// disables the term.
    adjusted_p: Option<f64>,
    /// Decline threshold for the unadjusted Pearson p; `None` disables the term.
    unadjusted_p: Option<f64>,
    /// Decline threshold for Fisher's exact p; `None` disables the term.
    fisher_p: Option<f64>,
}

impl CorrelationGate {
    /// A gate reading whichever terms were given a threshold.
    ///
    /// Takes all three at once rather than offering per-term builders because a
    /// gate's behaviour is a property of the whole term set — OR over the
    /// configured terms — so a half-built gate is not a meaningful intermediate
    /// state.
    #[inline]
    pub const fn new(
        adjusted_p: Option<f64>,
        unadjusted_p: Option<f64>,
        fisher_p: Option<f64>,
    ) -> Self {
        Self {
            adjusted_p,
            unadjusted_p,
            fisher_p,
        }
    }

    /// A gate that declines nothing, i.e. every term disabled. The default, and
    /// what a run that did not ask for a gate uses.
    #[inline]
    pub const fn disabled() -> Self {
        Self::new(None, None, None)
    }

    /// Whether any term is configured.
    ///
    /// The caller's cheap out: a disabled gate must cost nothing beyond this one
    /// branch, so default-off runs pay nothing for the feature existing.
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.adjusted_p.is_some() || self.unadjusted_p.is_some() || self.fisher_p.is_some()
    }

    /// The adjusted-correlation term's threshold, `None` when disabled.
    ///
    /// These three exist for the run metadata, which records what the operator
    /// asked for so a gate that could never fire (an adjusted term on a
    /// covariate-free run) is visible as configured-but-inert rather than
    /// indistinguishable from no gate at all.
    #[inline]
    pub const fn adjusted_p_threshold(&self) -> Option<f64> {
        self.adjusted_p
    }

    /// The unadjusted-correlation term's threshold, `None` when disabled.
    #[inline]
    pub const fn unadjusted_p_threshold(&self) -> Option<f64> {
        self.unadjusted_p
    }

    /// The Fisher term's threshold, `None` when disabled.
    #[inline]
    pub const fn fisher_p_threshold(&self) -> Option<f64> {
        self.fisher_p
    }

    /// This gate's threshold for one term, `None` when the term is disabled.
    #[inline]
    const fn threshold(&self, term: GateTerm) -> Option<f64> {
        match term {
            GateTerm::AdjustedP => self.adjusted_p,
            GateTerm::UnadjustedP => self.unadjusted_p,
            GateTerm::FisherP => self.fisher_p,
        }
    }

    /// Judge one pair.
    ///
    /// Returns `None` — the pair is fitted, and no gate statistic is reported —
    /// when the gate is disabled, and when every configured term's statistic is
    /// unavailable for this pair. That second case is the **fail-open** rule:
    /// there is nothing to judge on, and declining a pair on the strength of no
    /// evidence would discard it for the wrong reason. It is reachable in two
    /// distinct situations worth telling apart:
    ///
    /// - *Structurally*, for a whole run: an adjusted-only gate on a run with no
    ///   covariates, where `covariate_adjusted_stat` is `None` for every pair
    ///   because there is nothing to adjust for. Such a gate declines nothing at
    ///   all, which is why the run's resolved gate is recorded in its metadata.
    /// - *Per pair*, rarely: a pair whose residuals collapsed, or a table claimed
    ///   by the separation and constant-axis rules before the gate is reached.
    ///   Failing open here costs a fit that the degeneracy is about to fail
    ///   anyway with a more specific diagnosis.
    ///
    /// Otherwise returns the verdict built from exactly the terms that were both
    /// configured and available; whether it declines is
    /// [`CorrelationGateVerdict::declines`].
    #[inline]
    pub fn verdict(&self, stats: &GateStatistics) -> Option<CorrelationGateVerdict> {
        if !self.is_enabled() {
            return None;
        }
        let mut terms = [None; MAX_TERMS];
        let mut consulted = 0usize;
        for (slot, term) in terms.iter_mut().zip([
            GateTerm::AdjustedP,
            GateTerm::UnadjustedP,
            GateTerm::FisherP,
        ]) {
            // Both halves must be present: a configured term with no statistic is
            // skipped rather than counted as agreement, and an available
            // statistic whose term is disabled is not consulted at all.
            let (Some(threshold), Some(value)) = (self.threshold(term), term.value(stats)) else {
                continue;
            };
            *slot = Some(ConsultedTerm {
                term,
                value,
                threshold,
            });
            consulted += 1;
        }
        if consulted == 0 {
            return None;
        }
        Some(CorrelationGateVerdict { terms })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gate used by most tests below: all three terms at 0.10, so every test
    /// states only the statistics it cares about.
    fn three_way() -> CorrelationGate {
        CorrelationGate::new(Some(0.10), Some(0.10), Some(0.10))
    }

    fn stats(
        adjusted: Option<f64>,
        unadjusted: Option<f64>,
        fisher: Option<f64>,
    ) -> GateStatistics {
        GateStatistics {
            adjusted_p: adjusted,
            unadjusted_p: unadjusted,
            fisher_p: fisher,
        }
    }

    /// Default-off is load-bearing: a run that did not ask for a gate must be
    /// indistinguishable from one before the gate existed, which means no verdict
    /// at all rather than a verdict that happens not to decline.
    #[test]
    fn a_disabled_gate_is_not_enabled_and_produces_no_verdict() {
        let gate = CorrelationGate::disabled();
        assert!(!gate.is_enabled());
        assert_eq!(gate.verdict(&stats(Some(0.9), Some(0.9), Some(0.9))), None);
        assert_eq!(CorrelationGate::default(), gate, "off is the default");
    }

    #[test]
    fn any_configured_term_enables_the_gate() {
        for gate in [
            CorrelationGate::new(Some(0.10), None, None),
            CorrelationGate::new(None, Some(0.10), None),
            CorrelationGate::new(None, None, Some(0.10)),
        ] {
            assert!(gate.is_enabled(), "{gate:?}");
        }
    }

    /// The OR rule, in the direction that costs recall if it is wrong: one
    /// dissenting term keeps the pair even when the other two would decline it.
    ///
    /// This is the whole point of the gate. The 152 findings the marginal Fisher
    /// gate discarded on real data are exactly pairs shaped like this one — a null
    /// marginal table beside a significant adjusted signal — so a gate that
    /// declined here would reintroduce the measured defect it replaced.
    #[test]
    fn one_term_below_its_threshold_keeps_a_pair_the_others_would_decline() {
        let verdict = three_way()
            .verdict(&stats(Some(1e-9), Some(0.80), Some(0.75)))
            .expect("the gate ran");
        assert!(
            !verdict.declines(),
            "a single significant statistic is enough to earn the fit"
        );
        assert_eq!(verdict.consulted().count(), 3, "all three still voted");
    }

    /// The other direction: a decline requires unanimity among the terms that
    /// voted.
    #[test]
    fn a_pair_is_declined_only_when_every_consulted_term_agrees() {
        let gate = three_way();
        assert!(gate
            .verdict(&stats(Some(0.90), Some(0.80), Some(0.75)))
            .expect("ran")
            .declines());
        // Flip any one term below the threshold and the pair is kept.
        for stats in [
            stats(Some(0.01), Some(0.80), Some(0.75)),
            stats(Some(0.90), Some(0.01), Some(0.75)),
            stats(Some(0.90), Some(0.80), Some(0.01)),
        ] {
            assert!(
                !gate.verdict(&stats).expect("ran").declines(),
                "{stats:?} has a dissenting term"
            );
        }
    }

    /// An unavailable statistic must not count as agreement. Treating "no
    /// evidence" as "no association" is how a gate silently starts declining pairs
    /// on the strength of a missing number.
    ///
    /// The discriminating case: two terms would decline, the third is unavailable.
    /// The pair is still declined (the two that voted agree), but the verdict must
    /// report *two* terms, so the row does not claim a statistic it never read.
    #[test]
    fn an_unavailable_statistic_is_skipped_rather_than_counted_as_agreement() {
        let verdict = three_way()
            .verdict(&stats(None, Some(0.80), Some(0.75)))
            .expect("two terms are still judgeable");
        assert!(verdict.declines());
        assert_eq!(
            verdict.consulted().count(),
            2,
            "the absent term must not appear in the verdict at all"
        );
        assert!(
            !verdict.consulted().any(|c| c.term == GateTerm::AdjustedP),
            "and specifically not the one that was unavailable"
        );
    }

    /// The fail-open rule, stated for the case that actually occurs in
    /// production: an adjusted-only gate on a covariate-free run, where
    /// `covariate_adjusted_stat` is `None` for *every* pair.
    ///
    /// Such a gate declines nothing. That is deliberate — the alternative, gating
    /// on the marginal statistic under the adjusted term's threshold, is the exact
    /// confusion `covariate_adjusted_stat` exists to prevent (see its doc: `stat()`
    /// reports the unadjusted result under an adjusted name for an intercept-only
    /// design). The pair below has a strongly null marginal p that a `stat()`-based
    /// reading would have declined it on.
    #[test]
    fn an_adjusted_only_gate_fails_open_when_no_covariate_adjustment_exists() {
        let gate = CorrelationGate::new(Some(0.10), None, None);
        assert!(gate.is_enabled(), "the operator did configure a gate");
        assert_eq!(
            gate.verdict(&stats(None, Some(0.99), Some(0.99))),
            None,
            "with nothing to judge on, the pair is fitted rather than declined \
             on a statistic the gate was not configured to read"
        );
    }

    /// A configured term whose statistic is missing, with no other term
    /// configured, is the same fail-open case at the level of one pair.
    #[test]
    fn a_gate_with_no_available_statistic_fails_open_per_pair() {
        let gate = CorrelationGate::new(None, None, Some(0.10));
        assert_eq!(
            gate.verdict(&stats(Some(0.99), Some(0.99), None)),
            None,
            "a quantitative axis has no 2x2, so a fisher-only gate cannot judge it"
        );
    }

    /// A disabled term must not vote even when its statistic is available, or
    /// "gate on the adjusted correlation only" would silently be a three-way gate.
    #[test]
    fn a_disabled_term_does_not_vote_even_when_its_statistic_is_available() {
        let verdict = CorrelationGate::new(Some(0.10), None, None)
            .verdict(&stats(Some(0.90), Some(0.01), Some(0.01)))
            .expect("ran");
        assert!(
            verdict.declines(),
            "only the adjusted term was configured, and it declines"
        );
        assert_eq!(verdict.consulted().count(), 1);
        assert_eq!(
            verdict.consulted().next().map(|c| c.term),
            Some(GateTerm::AdjustedP)
        );
    }

    /// The comparison is `>=`, which is what makes `1.0` the
    /// compute-and-report-without-gating setting: every non-degenerate statistic
    /// is strictly below 1.0, while an exactly-null one sits at it. Flipping this
    /// to `>` would make `1.0` gate nothing at all and let every pair sitting
    /// exactly on a threshold through unremarked.
    #[test]
    fn the_gate_declines_at_the_threshold_not_merely_above_it() {
        let gate = CorrelationGate::new(Some(0.10), None, None);
        assert!(
            gate.verdict(&stats(Some(0.10), None, None))
                .expect("ran")
                .declines(),
            "a statistic exactly at the threshold is declined"
        );
        assert!(!gate
            .verdict(&stats(Some(0.099_999), None, None))
            .expect("ran")
            .declines());

        let never_gates = CorrelationGate::new(Some(1.0), None, None);
        assert!(
            !never_gates
                .verdict(&stats(Some(0.999_999), None, None))
                .expect("ran")
                .declines(),
            "at 1.0 every real statistic passes, which is the measurement mode"
        );
        assert!(
            never_gates
                .verdict(&stats(Some(1.0), None, None))
                .expect("ran")
                .declines(),
            "and only an exactly-null statistic is declined"
        );
    }

    /// A verdict that does not decline must still carry its terms, or the
    /// compute-without-gating mode reports nothing and a candidate gate's loss
    /// rate cannot be measured on real data before it is switched on.
    #[test]
    fn a_passing_verdict_still_reports_the_statistics_that_cleared_the_pair() {
        let verdict = three_way()
            .verdict(&stats(Some(1e-9), Some(1e-8), Some(1e-7)))
            .expect("ran");
        assert!(!verdict.declines());
        assert_eq!(verdict.consulted().count(), 3);
        assert_eq!(verdict.fisher_p(), Some(1e-7));
    }

    /// `fisher_p` is reported only when the Fisher term was actually consulted.
    /// The column has other sources, so a verdict must not claim to be one of them
    /// when the term was disabled.
    #[test]
    fn a_verdict_reports_fisher_p_only_when_the_fisher_term_was_consulted() {
        let three = three_way()
            .verdict(&stats(Some(0.5), Some(0.5), Some(0.42)))
            .expect("ran");
        assert_eq!(three.fisher_p(), Some(0.42));

        let adjusted_only = CorrelationGate::new(Some(0.10), None, None)
            .verdict(&stats(Some(0.5), Some(0.5), Some(0.42)))
            .expect("ran");
        assert_eq!(
            adjusted_only.fisher_p(),
            None,
            "the gate did not read it, so the verdict is not its source"
        );
    }

    /// The decline detail must name every term that agreed, with its value and
    /// threshold, so the decision is checkable from the row without knowing how
    /// the run was configured.
    #[test]
    fn the_decline_detail_names_each_consulted_term_with_its_value_and_threshold() {
        let detail = three_way()
            .verdict(&stats(Some(0.90), Some(0.80), Some(0.75)))
            .expect("ran")
            .decline_detail();
        for expected in [
            "p_adjusted = 9.000000e-1",
            "p_unadjusted = 8.000000e-1",
            "fisher_p = 7.500000e-1",
            "1.000000e-1",
        ] {
            assert!(
                detail.contains(expected),
                "{expected} missing from {detail}"
            );
        }
    }

    /// A term the gate could not read must be absent from the detail, so a row
    /// never claims a statistic that does not exist for it. This is the difference
    /// between "the adjusted correlation found nothing" and "there was no adjusted
    /// correlation".
    #[test]
    fn the_decline_detail_omits_a_term_whose_statistic_was_unavailable() {
        let detail = three_way()
            .verdict(&stats(None, Some(0.80), Some(0.75)))
            .expect("ran")
            .decline_detail();
        assert!(
            !detail.contains("p_adjusted"),
            "an unavailable term must not be cited as a reason: {detail}"
        );
        assert!(detail.contains("p_unadjusted"), "{detail}");
        assert!(detail.contains("fisher_p"), "{detail}");
    }

    /// Every term must have a distinct name matching its result column, since the
    /// detail's whole value is that a reader can look the cited number up on the
    /// same row.
    #[test]
    fn each_term_is_named_for_the_result_column_it_reads() {
        assert_eq!(GateTerm::AdjustedP.column_name(), "p_adjusted");
        assert_eq!(GateTerm::UnadjustedP.column_name(), "p_unadjusted");
        assert_eq!(GateTerm::FisherP.column_name(), "fisher_p");
    }

    /// `from_bundle` must read the *covariate-adjusted* statistic, not
    /// `stat()`. On an intercept-only design `stat()` returns the unadjusted
    /// Pearson result, so a gate built from it would compare the marginal
    /// statistic against the adjusted threshold — no independent second opinion,
    /// and an adjusted-only gate silently becomes a marginal one.
    #[test]
    fn from_bundle_leaves_the_adjusted_term_absent_for_an_intercept_only_design() {
        use crate::correlation::{correlation_bundle, AdjustedCorrelation};
        use empiroar_regression::{covariate_residualize, PValueFloor};
        use ndarray::{Array1, Array2};

        let predictor = Array1::from(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let response = Array1::from(vec![1.1, 2.2, 2.9, 4.3, 4.8]);
        let mut z = Array2::<f64>::zeros((predictor.len(), 1));
        z.column_mut(0).fill(1.0);
        let resid = covariate_residualize(z.view(), predictor.view(), response.view())
            .expect("residualize");
        let bundle = correlation_bundle(
            predictor.view(),
            response.view(),
            Some(&resid),
            PValueFloor::none(),
        )
        .expect("bundle");
        assert!(
            matches!(bundle.adjusted, AdjustedCorrelation::NotApplicable(_)),
            "the fixture must be the intercept-only case"
        );
        assert!(
            bundle.adjusted.stat().is_some(),
            "which does report an adjusted stat -- the trap this guards"
        );

        let stats = GateStatistics::from_bundle(Ok(&bundle), None);
        assert_eq!(
            stats.adjusted_p, None,
            "but there is no covariate adjustment, so the gate must see none"
        );
        assert_eq!(stats.unadjusted_p, Some(bundle.unadjusted.p_value));
    }

    /// A bundle that could not be produced at all leaves both correlation terms
    /// absent while `fisher_p` — which comes from the cross-tab, not the bundle —
    /// still reaches the gate.
    #[test]
    fn from_bundle_keeps_fisher_p_when_the_correlation_itself_failed() {
        let err = empiroar_regression::RegressionError::InsufficientSamples("n=1".into());
        let stats = GateStatistics::from_bundle(Err(&err), Some(0.42));
        assert_eq!(stats.adjusted_p, None);
        assert_eq!(stats.unadjusted_p, None);
        assert_eq!(
            stats.fisher_p,
            Some(0.42),
            "the cross-tab is independent of the correlation bundle"
        );
    }
}
