//! The counters the error ledger cannot keep.
//!
//! # Why these exist beside the ledger rather than inside it
//!
//! Most of what a run wants to report is already in the
//! [`ErrorLedger`](empiroar_runtime::run_errors::ErrorLedger), and duplicating it here
//! would create two answers to one question. These are the counts the ledger
//! structurally cannot give:
//!
//! - **Declines.**
//!   [`drain_into_summary`](empiroar_runtime::run_errors::ErrorLedger::drain_into_summary)
//!   zeroes `n_rows` for every disposition except `Exception`, and
//!   `ScreenedBeforeFitting` is a `Diagnostic` — so the summary reports *which
//!   exposures* were screened and never *how many pairs*. That number is the one an
//!   operator calibrating a threshold needs, and it is the only measure of what the
//!   screen actually saved. See [`CausalWorkUnit`](super::CausalWorkUnit).
//! - **Self pairs.** Skipping the diagonal is not an error of any disposition, so it
//!   has no ledger record at all — but without it `pairs_fitted` cannot be reconciled
//!   against the planned pair count.
//! - **Abandoned pairs.** An exposure that fails before its loop starts takes every
//!   one of its pairs with it, and the ledger records one entry for the exposure. How
//!   many pairs that entry stands for is not recoverable from it.
//! - **Successes.** The ledger records only what went wrong, by design.
//!
//! Together they make the pair accounting close:
//!
//! ```text
//! planned_pairs = pairs_fitted + pairs_declined + self_pairs_skipped
//!               + pairs_failed + pairs_abandoned
//! ```
//!
//! An identity that does not close is a run that lost pairs somewhere, which is
//! exactly the failure this crate's "every pair is accounted for" invariant is about.
//! It is asserted, not just documented — see this module's tests and the runner's.
//!
//! # Why abandoned pairs are counted rather than multiplied out
//!
//! The identity `failed_exposures x panel_width` is correct only
//! when every exposure sweeps the same number of outcomes. A
//! [`PairPolicy`](super::PairPolicy) does not guarantee that: an
//! [`ExplicitPairs`](super::PairPolicy::ExplicitPairs) plan is ragged by
//! construction, so one width times a count is a number belonging to no plan. The
//! exposure knows its own outcome count at the moment it fails, so it contributes
//! that — and the identity stops depending on the grid being rectangular.
//!
//! Relaxed ordering throughout: these are independent counters read once after every
//! task has joined, so there is nothing for a stronger ordering to synchronize.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Live counters for one run, shared across every exposure task.
#[derive(Debug, Default)]
pub struct CausalTallies {
    estimates: AtomicUsize,
    failed_fits: AtomicUsize,
    caveated_fits: AtomicUsize,
    declined: AtomicUsize,
    self_pairs_skipped: AtomicUsize,
    failed_exposures: AtomicUsize,
    exposures_without_instruments: AtomicUsize,
    pairs_abandoned: AtomicUsize,
    allowlist_variants_matched: AtomicUsize,
    exposures_with_allowlist_matches: AtomicUsize,
    exposures_with_zero_allowlist_matches: AtomicUsize,
}

impl CausalTallies {
    pub fn note_estimate(&self) {
        self.estimates.fetch_add(1, Ordering::Relaxed);
    }

    pub fn note_failed_fit(&self) {
        self.failed_fits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn note_caveat(&self) {
        self.caveated_fits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn note_declined(&self) {
        self.declined.fetch_add(1, Ordering::Relaxed);
    }

    pub fn note_self_pair_skipped(&self) {
        self.self_pairs_skipped.fetch_add(1, Ordering::Relaxed);
    }

    /// An exposure that failed before any of its pairs existed, so its pairs are
    /// absent rather than failed.
    ///
    /// `n_pairs_abandoned` is that exposure's own planned pair count, self pair
    /// included — the exposure is the only place it is known, and the accounting
    /// cannot recover it from a width.
    pub fn note_failed_exposure(&self, n_pairs_abandoned: usize) {
        self.failed_exposures.fetch_add(1, Ordering::Relaxed);
        self.pairs_abandoned
            .fetch_add(n_pairs_abandoned, Ordering::Relaxed);
    }

    /// An exposure no variant instrumented. Counted separately from
    /// [`Self::note_failed_exposure`] because the remedy differs: a discovery
    /// threshold to loosen, not a defect to fix.
    pub fn note_exposure_without_instruments(&self, n_pairs_abandoned: usize) {
        self.exposures_without_instruments
            .fetch_add(1, Ordering::Relaxed);
        self.pairs_abandoned
            .fetch_add(n_pairs_abandoned, Ordering::Relaxed);
    }

    /// One exposure's instrument-allowlist overlap.
    ///
    /// Separate from the pair accounting rather than a field on [`CausalCounts`]: this
    /// counts *variants*, not pairs, so adding it to the struct whose identity is
    /// about pairs would put two denominators in one place. It also keeps
    /// `CausalCounts` — which is mirrored by a Python dataclass, positionally — stable.
    pub fn note_allowlist_matches(&self, n_matched: usize) {
        self.allowlist_variants_matched
            .fetch_add(n_matched, Ordering::Relaxed);
        if n_matched > 0 {
            self.exposures_with_allowlist_matches
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.exposures_with_zero_allowlist_matches
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The allowlist overlap over the whole run, after the tasks have joined.
    pub fn allowlist_snapshot(&self) -> AllowlistMatches {
        AllowlistMatches {
            variants_matched: self.allowlist_variants_matched.load(Ordering::Relaxed),
            exposures_with_matches: self
                .exposures_with_allowlist_matches
                .load(Ordering::Relaxed),
            exposures_with_zero_matches: self
                .exposures_with_zero_allowlist_matches
                .load(Ordering::Relaxed),
        }
    }

    /// Snapshot every counter, after the tasks have joined.
    pub fn snapshot(&self) -> CausalCounts {
        CausalCounts {
            estimates: self.estimates.load(Ordering::Relaxed),
            failed_fits: self.failed_fits.load(Ordering::Relaxed),
            caveated_fits: self.caveated_fits.load(Ordering::Relaxed),
            declined: self.declined.load(Ordering::Relaxed),
            self_pairs_skipped: self.self_pairs_skipped.load(Ordering::Relaxed),
            failed_exposures: self.failed_exposures.load(Ordering::Relaxed),
            exposures_without_instruments: self
                .exposures_without_instruments
                .load(Ordering::Relaxed),
            pairs_abandoned: self.pairs_abandoned.load(Ordering::Relaxed),
        }
    }
}

/// A run's pair accounting, as reported on the summary and in the metadata.
///
/// Archived summaries may omit counters added by newer engines. Missing
/// counters deserialize as zero to preserve the original Python reader's
/// compatibility contract; serde still validates every supplied value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CausalCounts {
    /// Fits that produced an estimate, counted per (pair, method).
    pub estimates: usize,
    /// Fits that produced a failure row instead, counted per (pair, method) — plus
    /// one per pair whose harmonization failed before any method ran.
    pub failed_fits: usize,
    /// Estimates carrying at least one caveat, e.g. weak instruments.
    pub caveated_fits: usize,
    /// Pairs the screen declined, which is the only measure of what it saved.
    pub declined: usize,
    /// Self pairs skipped: one per trait on both axes, so one per trait in a full
    /// all-pairs run and only the overlap under a
    /// [`PairPolicy`](super::PairPolicy).
    pub self_pairs_skipped: usize,
    /// Exposures that failed before producing any pair.
    pub failed_exposures: usize,
    /// Exposures with no usable instrument: no variant reached the discovery
    /// threshold, or none that did was in the instrument allowlist. The two causes are
    /// distinguished by the ledger's detail rather than by separate counters, because
    /// the pair accounting treats them identically.
    pub exposures_without_instruments: usize,
    /// Pairs belonging to the exposures counted in the two fields above — the pairs
    /// the plan asked for and no fit was ever attempted on.
    pub pairs_abandoned: usize,
}

/// How much of a supplied instrument allowlist the run actually found.
///
/// Reported because a mismatch is silent otherwise: variant ids are matched by string
/// equality and empiroar does not normalize the `chr` prefix, so an allowlist written
/// against a differently-spelled tree parses cleanly and matches nothing. `Copy` and
/// counts-only, so it costs nothing to carry through a run that supplied no allowlist.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AllowlistMatches {
    /// Discovery-threshold variants the allowlist admitted, summed over exposures.
    pub variants_matched: usize,
    /// Exposures that matched at least one allowlisted variant.
    pub exposures_with_matches: usize,
    /// Exposures that matched none. Legitimate for one trait; a whole panel means the
    /// ids do not refer to this GWAS tree.
    pub exposures_with_zero_matches: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_tally_counts_nothing() {
        assert_eq!(CausalTallies::default().snapshot(), CausalCounts::default());
    }

    #[test]
    fn each_counter_is_independent() {
        let tallies = CausalTallies::default();
        tallies.note_estimate();
        tallies.note_estimate();
        tallies.note_failed_fit();
        tallies.note_caveat();
        tallies.note_declined();
        tallies.note_declined();
        tallies.note_declined();
        tallies.note_self_pair_skipped();
        tallies.note_failed_exposure(4);
        tallies.note_exposure_without_instruments(6);

        let counts = tallies.snapshot();
        assert_eq!(counts.estimates, 2);
        assert_eq!(counts.failed_fits, 1);
        assert_eq!(counts.caveated_fits, 1);
        assert_eq!(counts.declined, 3);
        assert_eq!(counts.self_pairs_skipped, 1);
        assert_eq!(counts.failed_exposures, 1);
        assert_eq!(counts.exposures_without_instruments, 1);
        assert_eq!(
            counts.pairs_abandoned, 10,
            "both exposure-level outcomes contribute their own pair counts"
        );
    }

    /// The two abandonment paths share one counter, and a ragged plan is exactly why:
    /// each exposure contributes its own width, so the total is not a multiple of
    /// anything.
    #[test]
    fn abandoned_pairs_accumulate_per_exposure_rather_than_by_a_shared_width() {
        let tallies = CausalTallies::default();
        tallies.note_failed_exposure(3);
        tallies.note_failed_exposure(1);
        tallies.note_exposure_without_instruments(7);

        let counts = tallies.snapshot();
        assert_eq!(counts.failed_exposures, 2);
        assert_eq!(counts.exposures_without_instruments, 1);
        assert_eq!(counts.pairs_abandoned, 11);
    }

    /// Counting from many threads must not lose an increment, since the decline count
    /// is the only record of what the screen saved and an undercount would make a
    /// threshold look cheaper than it is.
    #[test]
    fn concurrent_increments_are_not_lost() {
        let tallies = CausalTallies::default();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..1_000 {
                        tallies.note_declined();
                    }
                });
            }
        });
        assert_eq!(tallies.snapshot().declined, 8_000);
    }
}
