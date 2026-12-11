//! Binary case-count skip set for one GWAS run.
//!
//! The predicate is [`CaseCountGate::skips`]. This module only turns already
//! counted `(sample set, phenotype)` pairs into the pairs the runner declines.
//! It does no I/O and holds no repository handle. Quantitative phenotypes are
//! not an input: the caller never counts them.

use std::collections::{HashMap, HashSet};

use empiroar_core::phenotype::{
    BinaryCountGateSide, BinaryCountGateVerdict, CaseCountGate, PhenotypeBitmap, ResolvedThreshold,
    ThresholdSource,
};

/// One binary pair the gate declines, with the counts the diagnostic records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GatedBinaryPair {
    pub(crate) sample_set_id: String,
    pub(crate) phenotype_id: String,
    pub(crate) n_cases: u32,
    pub(crate) n_controls: u32,
    pub(crate) verdict: BinaryCountGateVerdict,
}

impl GatedBinaryPair {
    /// Case threshold, when the case side fired. Older readers look up
    /// `threshold` for this value.
    pub(crate) fn case_threshold(&self) -> Option<ResolvedThreshold> {
        self.verdict.case_threshold
    }

    /// Log line written before the offset search. Names both counts and
    /// only the side that fired, so a missing file and a gated pair do not
    /// share a message.
    pub(crate) fn log_line(&self) -> String {
        let mut parts = vec![format!(
            "Skipping binary phenotype '{}' for sample set '{}': n_cases={} n_controls={}",
            self.phenotype_id, self.sample_set_id, self.n_cases, self.n_controls
        )];
        let mut reasons = Vec::new();
        if let Some(threshold) = self.verdict.case_threshold {
            reasons.push(format!(
                "below min_case_count={} ({})",
                threshold.value,
                source_label(threshold.source)
            ));
        }
        if let Some(threshold) = self.verdict.control_threshold {
            reasons.push(format!(
                "below min_control_count={} ({})",
                threshold.value,
                source_label(threshold.source)
            ));
        }
        if !reasons.is_empty() {
            parts.push(reasons.join(" / "));
        }
        parts.join("; ")
    }

    /// Detail string recorded on the `insufficient_cases` diagnostic.
    pub(crate) fn detail(&self) -> String {
        match self.verdict.side {
            BinaryCountGateSide::Case => {
                let threshold = self.verdict.case_threshold.expect("case side fired");
                format!(
                    "Insufficient cases (n_cases={} < min_case_count={} from {}; n_controls={})",
                    self.n_cases,
                    threshold.value,
                    source_label(threshold.source),
                    self.n_controls
                )
            }
            BinaryCountGateSide::Control => {
                let threshold = self.verdict.control_threshold.expect("control side fired");
                format!(
                    "Insufficient controls (n_controls={} < min_control_count={} from {}; n_cases={})",
                    self.n_controls,
                    threshold.value,
                    source_label(threshold.source),
                    self.n_cases
                )
            }
            BinaryCountGateSide::Both => {
                let case_threshold = self.verdict.case_threshold.expect("case side fired");
                let control_threshold = self.verdict.control_threshold.expect("control side fired");
                format!(
                    "Insufficient cases and controls (n_cases={} < min_case_count={} from {}; n_controls={} < min_control_count={} from {})",
                    self.n_cases,
                    case_threshold.value,
                    source_label(case_threshold.source),
                    self.n_controls,
                    control_threshold.value,
                    source_label(control_threshold.source)
                )
            }
        }
    }

    pub(crate) fn payload(&self) -> crate::entities::GwasErrorPayload {
        crate::entities::GwasErrorPayload::CaseCountGate {
            n_cases: self.n_cases,
            n_controls: self.n_controls,
            threshold: self.case_threshold().map(|threshold| threshold.value),
            threshold_source: self.case_threshold().map(|threshold| threshold.source),
            gate: Some(self.verdict.side),
            min_control_count: self
                .verdict
                .control_threshold
                .map(|threshold| threshold.value),
            min_control_count_source: self
                .verdict
                .control_threshold
                .map(|threshold| threshold.source),
        }
    }
}

fn source_label(source: ThresholdSource) -> &'static str {
    match source {
        ThresholdSource::Global => "global",
        ThresholdSource::Override => "override",
    }
}

/// Pairs declined by an active gate, keyed by sample set.
///
/// An off gate is not represented: callers return before allocating one.
/// Each pair is held once. `pairs[..recorded]` have been handed out by
/// [`Self::take_unrecorded`].
#[derive(Debug, Default)]
pub(crate) struct CaseCountSkipSet {
    by_sample_set: HashMap<String, HashSet<String>>,
    pairs: Vec<GatedBinaryPair>,
    recorded: usize,
}

impl CaseCountSkipSet {
    pub(crate) fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Add `other`'s pairs that this set does not hold.
    pub(crate) fn merge(&mut self, other: Self) {
        for pair in other.pairs {
            if self
                .by_sample_set
                .entry(pair.sample_set_id.clone())
                .or_default()
                .insert(pair.phenotype_id.clone())
            {
                self.pairs.push(pair);
            }
        }
    }

    /// The pairs added since the previous call. Each pair is returned by
    /// exactly one call, so it is warned about and recorded once.
    pub(crate) fn take_unrecorded(&mut self) -> &[GatedBinaryPair] {
        let start = std::mem::replace(&mut self.recorded, self.pairs.len());
        &self.pairs[start..]
    }

    /// Ancestries in which every requested binary phenotype was declined.
    ///
    /// An ancestry with no gated pair is absent. `n_pairs` counts requested
    /// binary ids the gate declined. An unrequested id in the skip set does
    /// not increase it.
    pub(crate) fn fully_gated_sample_sets(
        &self,
        requested_binary_ids: &[String],
    ) -> Vec<crate::metadata::GatedSampleSet> {
        if requested_binary_ids.is_empty() {
            return Vec::new();
        }
        let mut notes: Vec<crate::metadata::GatedSampleSet> = self
            .by_sample_set
            .iter()
            .filter_map(|(sample_set_id, gated)| {
                let covers_all = requested_binary_ids
                    .iter()
                    .all(|phenotype_id| gated.contains(phenotype_id));
                if !covers_all {
                    return None;
                }
                let n_pairs = requested_binary_ids
                    .iter()
                    .filter(|phenotype_id| gated.contains(phenotype_id.as_str()))
                    .count() as u32;
                Some(crate::metadata::GatedSampleSet {
                    sample_set_id: sample_set_id.clone(),
                    n_pairs,
                })
            })
            .collect();
        notes.sort_by(|left, right| left.sample_set_id.cmp(&right.sample_set_id));
        notes
    }

    pub(crate) fn contains(&self, sample_set_id: &str, phenotype_id: &str) -> bool {
        self.by_sample_set
            .get(sample_set_id)
            .is_some_and(|ids| ids.contains(phenotype_id))
    }

    /// Phenotype ids declined in every configured sample set.
    ///
    /// The all-samples warm-up fits a phenotype that survives in any set, so
    /// only an everywhere-gated id is dropped from that input. An empty
    /// sample-set list gates nothing: there is no set the phenotype failed in.
    pub(crate) fn phenotypes_gated_in_every_sample_set<'a>(
        &self,
        sample_set_ids: impl IntoIterator<Item = &'a str>,
    ) -> HashSet<&str> {
        let sample_set_ids: Vec<&str> = sample_set_ids.into_iter().collect();
        if sample_set_ids.is_empty() {
            return HashSet::new();
        }
        let mut everywhere: Option<HashSet<&str>> = None;
        for sample_set_id in sample_set_ids {
            let Some(gated) = self.by_sample_set.get(sample_set_id) else {
                return HashSet::new();
            };
            everywhere = Some(match everywhere {
                None => gated.iter().map(String::as_str).collect(),
                Some(so_far) => gated
                    .iter()
                    .map(String::as_str)
                    .filter(|id| so_far.contains(id))
                    .collect(),
            });
        }
        everywhere.unwrap_or_default()
    }
}

/// Pre-LOCO case and control counts for one loaded binary pair.
///
/// The runner counts once, on the index set the null model would use before
/// LOCO trimming, and passes the numbers in. This function does not walk a
/// phenotype bitmap.
pub(crate) fn gate_counted_pairs(
    gate: &CaseCountGate,
    counts: impl IntoIterator<Item = (String, String, u32, u32)>,
) -> CaseCountSkipSet {
    let mut skip_set = CaseCountSkipSet::default();
    if !gate.is_active() {
        return skip_set;
    }
    for (sample_set_id, phenotype_id, n_cases, n_controls) in counts {
        let Some(verdict) = gate.evaluate(&sample_set_id, n_cases, n_controls) else {
            continue;
        };
        skip_set
            .by_sample_set
            .entry(sample_set_id.clone())
            .or_default()
            .insert(phenotype_id.clone());
        skip_set.pairs.push(GatedBinaryPair {
            sample_set_id,
            phenotype_id,
            n_cases,
            n_controls,
            verdict,
        });
    }
    skip_set
}

/// Case and control counts of one loaded binary phenotype on a pre-LOCO
/// eligible bitmap. `n_cases` is the cardinality of `phenotype.cases` inside
/// that bitmap minus `phenotype.missing`.
pub(crate) fn count_binary_on_eligible(
    phenotype: &PhenotypeBitmap,
    eligible: &croaring::Bitmap,
) -> (u32, u32) {
    let counts = phenotype.case_control_counts(eligible);
    (counts.n_cases as u32, counts.n_controls as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_core::phenotype::ThresholdSource;

    fn bitmap(indices: &[u32]) -> croaring::Bitmap {
        croaring::Bitmap::of(indices)
    }

    fn phenotype(id: &str, cases: &[u32], missing: &[u32]) -> PhenotypeBitmap {
        PhenotypeBitmap {
            id: id.to_string(),
            cases: bitmap(cases),
            missing: bitmap(missing),
        }
    }

    #[test]
    fn global_threshold_skips_only_pairs_below_it() {
        let gate = CaseCountGate::from_pairs(Some(10), []);
        let skip = gate_counted_pairs(
            &gate,
            [
                ("EUR".to_string(), "rare".to_string(), 3, 840),
                ("EUR".to_string(), "common".to_string(), 12, 800),
                ("AFR".to_string(), "rare".to_string(), 9, 100),
            ],
        );

        assert!(skip.contains("EUR", "rare"));
        assert!(!skip.contains("EUR", "common"));
        assert!(skip.contains("AFR", "rare"));
        assert_eq!(skip.pairs.len(), 2);
        let eur = skip
            .pairs
            .iter()
            .find(|pair| pair.sample_set_id == "EUR")
            .unwrap();
        assert_eq!(eur.n_cases, 3);
        assert_eq!(eur.n_controls, 840);
        assert_eq!(eur.case_threshold().unwrap().value, 10);
        assert_eq!(
            eur.case_threshold().unwrap().source,
            ThresholdSource::Global
        );
        assert_eq!(
            eur.detail(),
            "Insufficient cases (n_cases=3 < min_case_count=10 from global; n_controls=840)"
        );
    }

    /// A pair a later slice gates again is held once, and each pair is
    /// handed out for recording by exactly one `take_unrecorded` call.
    #[test]
    fn each_gated_pair_is_held_and_handed_out_for_recording_once() {
        let gate = CaseCountGate::from_pairs(Some(10), []);
        let keys = |pairs: &[GatedBinaryPair]| -> Vec<String> {
            pairs
                .iter()
                .map(|pair| format!("{}/{}", pair.sample_set_id, pair.phenotype_id))
                .collect()
        };
        let mut skip = CaseCountSkipSet::default();
        skip.merge(gate_counted_pairs(
            &gate,
            [("EUR".to_string(), "rare".to_string(), 3, 840)],
        ));
        assert_eq!(keys(skip.take_unrecorded()), ["EUR/rare"]);

        let later = gate_counted_pairs(
            &gate,
            [
                ("EUR".to_string(), "rare".to_string(), 3, 840),
                ("EUR".to_string(), "late".to_string(), 1, 840),
            ],
        );
        skip.merge(later);
        assert_eq!(keys(&skip.pairs), ["EUR/rare", "EUR/late"]);
        assert_eq!(keys(skip.take_unrecorded()), ["EUR/late"]);
        assert!(skip.take_unrecorded().is_empty());
    }

    #[test]
    fn override_replaces_the_global_threshold_and_zero_disables_that_set() {
        let gate =
            CaseCountGate::from_pairs(Some(10), [("AFR".to_string(), 2), ("EAS".to_string(), 0)]);
        let skip = gate_counted_pairs(
            &gate,
            [
                ("AFR".to_string(), "rare".to_string(), 1, 40),
                ("AFR".to_string(), "kept".to_string(), 2, 40),
                ("EAS".to_string(), "zero".to_string(), 0, 20),
                ("EUR".to_string(), "rare".to_string(), 3, 840),
            ],
        );

        assert!(skip.contains("AFR", "rare"));
        assert!(!skip.contains("AFR", "kept"));
        assert!(!skip.contains("EAS", "zero"));
        assert!(skip.contains("EUR", "rare"));
        let afr = skip
            .pairs
            .iter()
            .find(|pair| pair.sample_set_id == "AFR")
            .unwrap();
        assert_eq!(
            afr.case_threshold().unwrap().source,
            ThresholdSource::Override
        );
        assert_eq!(
            afr.detail(),
            "Insufficient cases (n_cases=1 < min_case_count=2 from override; n_controls=40)"
        );
    }

    #[test]
    fn equality_is_kept_and_an_unknown_sample_set_is_not_an_error() {
        let gate = CaseCountGate::from_pairs(Some(10), []);
        let skip = gate_counted_pairs(
            &gate,
            [
                ("EUR".to_string(), "exact".to_string(), 10, 90),
                ("UNKNOWN".to_string(), "rare".to_string(), 4, 10),
            ],
        );

        assert!(!skip.contains("EUR", "exact"));
        assert!(skip.contains("UNKNOWN", "rare"));
        assert_eq!(
            skip.pairs[0].case_threshold().unwrap().source,
            ThresholdSource::Global,
            "an unknown id falls through to the global threshold"
        );
    }

    #[test]
    fn an_off_gate_returns_an_empty_skip_set_without_reading_counts() {
        let gate = CaseCountGate::off();
        assert!(!gate.is_active());
        let skip = gate_counted_pairs(&gate, std::iter::empty());
        assert!(skip.is_empty());
        assert!(!skip.contains("EUR", "anything"));
    }

    #[test]
    fn everywhere_gated_ids_exclude_a_phenotype_kept_in_another_set() {
        let gate = CaseCountGate::from_pairs(Some(10), [("EUR".to_string(), 2)]);
        let skip = gate_counted_pairs(
            &gate,
            [
                ("AFR".to_string(), "rare".to_string(), 3, 40),
                ("EUR".to_string(), "rare".to_string(), 3, 80),
                ("AFR".to_string(), "gone".to_string(), 1, 40),
                ("EUR".to_string(), "gone".to_string(), 1, 80),
            ],
        );

        let everywhere = skip.phenotypes_gated_in_every_sample_set(["AFR", "EUR"]);
        assert_eq!(everywhere, HashSet::from(["gone"]));
        assert!(skip
            .phenotypes_gated_in_every_sample_set(["AFR"])
            .contains("rare"));
    }

    #[test]
    fn count_uses_the_eligible_bitmap_minus_missing() {
        let phenotype = phenotype("bt", &[0, 2, 7], &[1, 3]);
        let eligible = bitmap(&[0, 1, 2, 3, 4, 5]);
        assert_eq!(count_binary_on_eligible(&phenotype, &eligible), (2, 2));
    }

    /// A control-only skip omits the case threshold. A both-sides skip
    /// records each threshold under its own field.
    #[test]
    fn control_and_both_payloads_name_only_the_side_that_fired() {
        let gate = CaseCountGate::from_case_and_control_pairs(Some(10), [], Some(50), []);
        let skip = gate_counted_pairs(
            &gate,
            [
                ("EUR".to_string(), "few_controls".to_string(), 20, 40),
                ("AFR".to_string(), "both".to_string(), 3, 10),
                ("EUR".to_string(), "kept".to_string(), 20, 50),
            ],
        );
        assert!(!skip.contains("EUR", "kept"));
        let control = skip
            .pairs
            .iter()
            .find(|pair| pair.phenotype_id == "few_controls")
            .unwrap();
        assert!(control.case_threshold().is_none());
        assert_eq!(
            control.detail(),
            "Insufficient controls (n_controls=40 < min_control_count=50 from global; n_cases=20)"
        );
        assert!(
            control
                .log_line()
                .contains("below min_control_count=50 (global)"),
            "{}",
            control.log_line()
        );
        assert!(
            !control.log_line().contains("min_case_count"),
            "{}",
            control.log_line()
        );
        match control.payload() {
            crate::entities::GwasErrorPayload::CaseCountGate {
                threshold,
                threshold_source,
                gate,
                min_control_count,
                min_control_count_source,
                ..
            } => {
                assert!(threshold.is_none());
                assert!(threshold_source.is_none());
                assert_eq!(gate, Some(BinaryCountGateSide::Control));
                assert_eq!(min_control_count, Some(50));
                assert_eq!(min_control_count_source, Some(ThresholdSource::Global));
            }
            other => panic!("expected a case-count payload, got {other:?}"),
        }

        let both = skip
            .pairs
            .iter()
            .find(|pair| pair.phenotype_id == "both")
            .unwrap();
        assert!(both.log_line().contains("min_case_count=10"));
        assert!(both.log_line().contains("min_control_count=50"));
        match both.payload() {
            crate::entities::GwasErrorPayload::CaseCountGate {
                threshold,
                gate,
                min_control_count,
                ..
            } => {
                assert_eq!(threshold, Some(10));
                assert_eq!(gate, Some(BinaryCountGateSide::Both));
                assert_eq!(min_control_count, Some(50));
            }
            other => panic!("expected a case-count payload, got {other:?}"),
        }
    }

    /// An ancestry is noted only when every requested binary id is gated.
    /// `n_pairs` counts those requested ids, not an unrequested id that also
    /// happens to be in the skip set. A quantitative id is not in the
    /// requested list, so it does not keep the note off.
    #[test]
    fn fully_gated_notes_only_ancestries_that_cover_every_requested_binary() {
        let gate = CaseCountGate::from_pairs(Some(10), []);
        let skip = gate_counted_pairs(
            &gate,
            [
                ("AFR".to_string(), "rare".to_string(), 1, 40),
                ("EUR".to_string(), "rare".to_string(), 1, 80),
                ("EUR".to_string(), "common".to_string(), 20, 80),
            ],
        );
        let notes = skip.fully_gated_sample_sets(&["rare".to_string(), "common".to_string()]);
        assert!(
            notes.is_empty(),
            "AFR never counted common, so it does not cover every requested id: {notes:?}"
        );
        let afr_only = skip.fully_gated_sample_sets(&["rare".to_string()]);
        assert!(
            afr_only
                .iter()
                .any(|note| note.sample_set_id == "AFR" && note.n_pairs == 1),
            "{afr_only:?}"
        );
        assert!(skip
            .fully_gated_sample_sets(&["rare".to_string()])
            .iter()
            .any(|note| note.sample_set_id == "EUR" && note.n_pairs == 1));
        assert!(skip.fully_gated_sample_sets(&[]).is_empty());
        // An unrequested gated id must not inflate the requested-pair count.
        let extra = gate_counted_pairs(
            &gate,
            [
                ("AFR".to_string(), "rare".to_string(), 1, 40),
                ("AFR".to_string(), "unrequested".to_string(), 1, 40),
            ],
        );
        let notes = extra.fully_gated_sample_sets(&["rare".to_string()]);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].n_pairs, 1);
    }
}
