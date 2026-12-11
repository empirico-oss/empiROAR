//! The unit the error ledger keys its records on.

use serde::{Deserialize, Serialize};

/// One exposure — the unit this run plans, schedules, and records against.
///
/// # Why the exposure and not the pair
///
/// Every other engine in this workspace keys its work unit on the thing a result
/// row is about: GWAS on `(sample_set, phenotype, chromosome)`, pheno-assoc on
/// `(predictor, response)`. The analogous choice here is the ordered pair, and it
/// is the wrong one — not stylistically, but by an argument about size that the
/// pair space makes and the other engines' do not.
///
/// [`ErrorLedger`](empiroar_runtime::run_errors::ErrorLedger) keys a `DashMap` on
/// `(work_unit, kind)`. A declined pair is recorded, by design, and declines are
/// O(K²): at K = 15,000 that is 2.25×10⁸ entries, each a two-`String` key plus an
/// atomic and two `OnceLock`s — tens of gigabytes of bookkeeping, spent in the
/// mode that exists *because* per-pair recording is too expensive. A per-pair work
/// unit would make [`DeclineRecording::Counts`](super::DeclineRecording) cost more
/// than the [`PerPair`](super::DeclineRecording::PerPair) rows it was introduced
/// to avoid.
///
/// Keyed on the exposure, the ledger holds O(K) entries and the ledger's own
/// aggregation does the work: `record_batch` sums counts per `(work_unit, kind)`,
/// so one exposure's 14,999 declines collapse into one entry.
///
/// # What that gives up, stated rather than left to be discovered
///
/// A ledger record names the exposure, not the pair. That is a real loss of
/// resolution and it is bounded: a *failure* also emits an `mr_results` row
/// carrying both trait ids, so the pair-level fact is queryable where pair-level
/// facts belong. What the ledger answers is the run-level question — which kinds
/// occurred, how widely, with one example detail each — and for that the exposure
/// is the useful grain.
///
/// The second loss is not obvious and is the reason the run keeps its own
/// counters. [`ErrorLedger::drain_into_summary`](empiroar_runtime::run_errors::ErrorLedger::drain_into_summary)
/// zeroes `n_rows` for every disposition except `Exception`, so a `Diagnostic`
/// record carries **no count** into the summary — the totals block reports how many
/// exposures saw declines, never how many declines there were. So "counted by the
/// ledger without a row" is only half true, and the decline total is carried
/// explicitly on [`PairwiseMrSummary`](super::PairwiseMrSummary) instead of being read back
/// out of the error summary.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CausalWorkUnit {
    pub exposure_id: String,
}

impl CausalWorkUnit {
    pub fn new(exposure_id: &str) -> Self {
        CausalWorkUnit {
            exposure_id: exposure_id.to_string(),
        }
    }
}

impl std::fmt::Display for CausalWorkUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.exposure_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_runtime::run_errors::{ErrorLedger, ErrorRecorder};
    use std::collections::HashSet;

    use crate::error::CausalErrorKind;

    type Ledger = ErrorLedger<CausalWorkUnit, CausalErrorKind, ()>;

    #[test]
    fn a_work_unit_round_trips_through_json_and_renders_its_exposure() {
        let unit = CausalWorkUnit::new("ldl");
        let json = serde_json::to_string(&unit).expect("serializable");
        let back: CausalWorkUnit = serde_json::from_str(&json).expect("deserializable");
        assert_eq!(back, unit);
        assert_eq!(unit.to_string(), "ldl");
    }

    /// The reason this type is the exposure. Every pair of a K-trait panel declines,
    /// and the ledger must hold O(K) entries rather than O(K²) — which at the target
    /// K is the difference between kilobytes and tens of gigabytes.
    ///
    /// Asserted on the drained summary rather than on the map, because the entry
    /// count is not observable from outside; what is observable is that K(K−1)
    /// declines produce K records.
    #[test]
    fn k_squared_declines_produce_k_ledger_records_not_k_squared() {
        const K: usize = 40;
        let traits: Vec<String> = (0..K).map(|i| format!("trait{i}")).collect();
        let ledger: Ledger = ErrorLedger::new(None);

        for exposure in &traits {
            let unit = CausalWorkUnit::new(exposure);
            for outcome in &traits {
                if outcome == exposure {
                    continue;
                }
                ledger.record(
                    &unit,
                    CausalErrorKind::ScreenedBeforeFitting,
                    Some("abs_trait_correlation = 0.0100 < 0.1000"),
                );
            }
        }

        let summary = ledger.drain_into_summary();
        assert_eq!(
            summary.diagnostics.len(),
            K,
            "one record per exposure, not one per pair"
        );
        let exposures: HashSet<&str> = summary
            .diagnostics
            .iter()
            .map(|record| record.work_unit.exposure_id.as_str())
            .collect();
        assert_eq!(exposures.len(), K);
        assert_eq!(
            summary
                .totals
                .diagnostics_per_kind
                .get("screened_before_fitting"),
            Some(&(K as u64)),
            "the per-kind total counts work units, which is why it is K"
        );
    }

    /// Pins the second loss the type docs describe, because the runner's own decline
    /// counter exists solely because of it: a `Diagnostic` record reaches the summary
    /// with `n_rows` zeroed, so the ledger cannot be asked how many declines
    /// happened. If this ever stops being true, the counter becomes redundant and
    /// this test is where that shows up.
    #[test]
    fn a_diagnostic_record_carries_no_count_into_the_summary() {
        let ledger: Ledger = ErrorLedger::new(None);
        let unit = CausalWorkUnit::new("ldl");
        for _ in 0..7 {
            ledger.record(&unit, CausalErrorKind::ScreenedBeforeFitting, None);
        }

        let summary = ledger.drain_into_summary();
        assert_eq!(summary.diagnostics.len(), 1);
        assert_eq!(
            summary.diagnostics[0].n_rows, 0,
            "seven declines, and the record reports none of them"
        );
    }
}
