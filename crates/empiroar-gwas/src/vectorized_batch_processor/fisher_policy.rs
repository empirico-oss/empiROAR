//! The one rule set that decides whether Fisher's exact test writes a binary
//! row's headline.
//!
//! A route names its [`FisherOpportunity`] and acts on the returned
//! [`FisherDecision`]. No route reads a Fisher threshold itself to choose a
//! headline. The companion `fe_p_value` mode is not a headline rule and is
//! not stored here; the one opportunity whose rule reads it carries it.
//!
//! `decide` is pure and cheap, and a route may ask it more than once for the
//! same row. One `(variant, phenotype)` row can meet several opportunities (a
//! called-cell check, then a correction ceiling, then a failed fit at
//! finalize), and one opportunity can be asked twice: the null-model
//! disposition is read at precompute logging and again at resolution. A
//! decline must not allocate, and a sparse-correction skip detail is formatted
//! only on emit. The expected min cell is derived from the table only after
//! that correction's fallback is armed, so the opportunity carries the table
//! and not the value.

use super::config::FeScoreRowMode;
use super::fisher_fallback::{CorrectionKind, FisherFallback};
use crate::entities::{BinaryContingencyTable, GwasError, GwasErrorKind};

/// A binary row with fewer valid samples than this takes Fisher's exact.
pub(crate) const FEW_SAMPLES_FISHER_FLOOR: u32 = 10;

/// A point where a binary row could take Fisher's exact test as its headline.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FisherOpportunity<'t> {
    /// Fewer than ten samples survive the weight gate.
    FewSamples,
    /// Smallest cell of the called 2x2 table.
    LowCalledCell { min_cell_count: u32 },
    /// A SPA or Firth correction's gate is open on this score row.
    ///
    /// The MAC ceiling compares `table.minor_allele_count()`, the emitted
    /// row's effective minor allele count. The opportunity does not
    /// carry a separate allele count.
    SparseCorrection {
        kind: CorrectionKind,
        table: &'t BinaryContingencyTable,
    },
    /// The score test returned an error instead of a row. Not ceiling-gated:
    /// a `score_computation` error is always relabelled.
    ScoreError,
    /// A score, SPA, or Firth fit finished without a finite headline.
    FailedFit { table: &'t BinaryContingencyTable },
    /// The standard null model is missing or unusable for the triplet.
    /// `companion` is the run's companion `fe_p_value` mode.
    NoNullModel { companion: FeScoreRowMode },
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum FisherDecision {
    /// Fisher writes the headline. `reason` is set when the policy itself
    /// names the cause. A failed fit and a missing null model keep the
    /// caller's own failure. `route` is the opportunity that emitted.
    Emit {
        reason: Option<GwasError>,
        route: crate::entities::FisherRoute,
    },
    /// The route continues without Fisher.
    Decline,
}

/// Fisher headline rules of one run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FisherHeadline {
    /// Exclusive called-cell threshold. `0` never routes on the cell.
    min_cell_count: u32,
    /// Ceilings of the sparse-correction route, shared by SPA and Firth.
    sparse: FisherFallback,
    #[cfg(test)]
    decline_every_opportunity: bool,
}

impl Default for FisherHeadline {
    fn default() -> Self {
        Self {
            min_cell_count: crate::run::defaults::GWAS_MIN_CELL_COUNT,
            sparse: FisherFallback::live_default(),
            #[cfg(test)]
            decline_every_opportunity: false,
        }
    }
}

impl FisherHeadline {
    /// A called min cell strictly below `threshold` takes Fisher.
    pub(crate) fn with_min_cell_count(mut self, threshold: u32) -> Self {
        self.min_cell_count = threshold;
        self
    }

    /// Inclusive sparse-correction ceilings. `0` on either disables the
    /// route.
    pub(crate) fn with_sparse_fallback(mut self, max_mac: u32, max_emcc: f64) -> Self {
        self.sparse = FisherFallback::new(max_mac, max_emcc);
        self
    }

    /// These rules, except that every opportunity declines, so a test can
    /// prove a call site honors a decline.
    #[cfg(test)]
    pub(crate) fn declining_for_test(mut self) -> Self {
        self.decline_every_opportunity = true;
        self
    }

    #[inline]
    pub(crate) fn decide(self, opportunity: FisherOpportunity<'_>) -> FisherDecision {
        #[cfg(test)]
        if self.decline_every_opportunity {
            return FisherDecision::Decline;
        }
        let route = crate::entities::FisherRoute::of_opportunity(&opportunity);
        match opportunity {
            FisherOpportunity::FewSamples => FisherDecision::Emit {
                reason: Some(GwasError::from_kind(
                    GwasErrorKind::FisherFallbackInsufficientSamplesForRegression,
                )),
                route,
            },
            FisherOpportunity::LowCalledCell { min_cell_count } => {
                if min_cell_count < self.min_cell_count {
                    FisherDecision::Emit {
                        reason: None,
                        route,
                    }
                } else {
                    FisherDecision::Decline
                }
            }
            FisherOpportunity::SparseCorrection { kind, table } => {
                self.sparse_correction(kind, table, route)
            }
            FisherOpportunity::ScoreError => FisherDecision::Emit {
                reason: None,
                route,
            },
            // Inside the ceilings a triggered correction is replaced before it
            // runs, so a failed fit there is mostly the cross-ancestry
            // reprocess. The reprocess is always attempted; only this failure
            // label is ceiling-gated.
            FisherOpportunity::FailedFit { table } => {
                if self.sparse.triggers(table) {
                    FisherDecision::Emit {
                        reason: None,
                        route,
                    }
                } else {
                    FisherDecision::Decline
                }
            }
            FisherOpportunity::NoNullModel { companion } => {
                if companion == FeScoreRowMode::Always {
                    FisherDecision::Emit {
                        reason: None,
                        route,
                    }
                } else {
                    FisherDecision::Decline
                }
            }
        }
    }

    /// `error_details` of a row the called-cell route sent to Fisher.
    pub(crate) fn called_cell_note(self, min_cell_count: u32) -> String {
        format!(
            "Fisher's exact: called min cell count {min_cell_count} < --fet-min-cell-count {}",
            self.min_cell_count
        )
    }

    /// `(max_mac, max_emcc)` of the sparse-correction route.
    #[cfg(test)]
    pub(crate) fn sparse_ceilings_for_test(self) -> (u32, f64) {
        self.sparse.ceilings()
    }

    #[inline]
    fn sparse_correction(
        self,
        kind: CorrectionKind,
        table: &BinaryContingencyTable,
        route: crate::entities::FisherRoute,
    ) -> FisherDecision {
        if !self.sparse.triggers(table) {
            return FisherDecision::Decline;
        }
        FisherDecision::Emit {
            reason: Some(GwasError::new(
                GwasErrorKind::RegressionSkippedLowSampleBound,
                Some(self.sparse.skip_detail(kind, table)),
            )),
            route,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::FisherRoute;

    const VARIANT_COUNT: usize = 6;

    /// No wildcard: a new opportunity does not compile until it is indexed
    /// here, and the matrix test then fails until it has a case.
    fn variant_index(opportunity: &FisherOpportunity<'_>) -> usize {
        match opportunity {
            FisherOpportunity::FewSamples => 0,
            FisherOpportunity::LowCalledCell { .. } => 1,
            FisherOpportunity::SparseCorrection { .. } => 2,
            FisherOpportunity::ScoreError => 3,
            FisherOpportunity::FailedFit { .. } => 4,
            FisherOpportunity::NoNullModel { .. } => 5,
        }
    }

    /// `n` genotyped samples, `cases` of them cases, `minor` minor alleles all
    /// carried by controls. Expected min cell is `cases * minor / n` while
    /// cases are the scarce arm.
    fn table(n: u32, cases: u32, minor: u32) -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: 0,
            n_ref_cases: 2 * cases,
            n_alt_controls: minor,
            n_ref_controls: 2 * (n - cases) - minor,
            n,
            n_cases: cases,
            n_controls: n - cases,
            n_alt_alleles: minor,
            n_ref_alleles: 2 * n - minor,
            min_cell_count: 0,
            n_gt_missing: 0,
        }
    }

    /// ALT-major table: 78 ALT alleles, effective MAC 2. Expected min cell is
    /// `10 * 2 / 40 = 0.5`. A score-set ALT census of 78 would stay under
    /// the MAC ceiling too, so the detail pins the row effective MAC.
    fn alt_major_table() -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: 10,
            n_ref_cases: 0,
            n_alt_controls: 28,
            n_ref_controls: 2,
            n: 40,
            n_cases: 10,
            n_controls: 30,
            n_alt_alleles: 78,
            n_ref_alleles: 2,
            min_cell_count: 0,
            n_gt_missing: 0,
        }
    }

    fn emit(reason: Option<GwasError>, route: FisherRoute) -> FisherDecision {
        FisherDecision::Emit { reason, route }
    }

    fn skip_reason(kind: CorrectionKind, table: &BinaryContingencyTable) -> FisherDecision {
        emit(
            Some(GwasError::new(
                GwasErrorKind::RegressionSkippedLowSampleBound,
                Some(FisherFallback::live_default().skip_detail(kind, table)),
            )),
            FisherRoute::SparseCorrection,
        )
    }

    #[test]
    fn decision_matrix_covers_every_opportunity() {
        let live = FisherHeadline::default();
        let threshold_5 = live.with_min_cell_count(5);
        let sparse_off = live.with_sparse_fallback(0, 3.0);
        let on_both_ceilings = table(1000, 30, 100);
        let over_mac = table(1000, 5, 101);
        let over_emcc = table(1000, 31, 100);
        let no_null_model = |companion| FisherOpportunity::NoNullModel { companion };
        let sparse_at = |kind, table| FisherOpportunity::SparseCorrection { kind, table };
        let failed = |table| FisherOpportunity::FailedFit { table };
        let firth = CorrectionKind::Firth;
        let spa = CorrectionKind::Spa;

        let cases: Vec<(&str, FisherHeadline, FisherOpportunity<'_>, FisherDecision)> = vec![
            (
                "valid_count < 10",
                live,
                FisherOpportunity::FewSamples,
                emit(
                    Some(GwasError::from_kind(
                        GwasErrorKind::FisherFallbackInsufficientSamplesForRegression,
                    )),
                    FisherRoute::FewSamples,
                ),
            ),
            (
                "the called-cell route is off by default",
                live,
                FisherOpportunity::LowCalledCell { min_cell_count: 0 },
                FisherDecision::Decline,
            ),
            (
                "called cell below an opted-in threshold",
                threshold_5,
                FisherOpportunity::LowCalledCell { min_cell_count: 4 },
                emit(None, FisherRoute::CalledCell),
            ),
            (
                "called cell at the threshold",
                threshold_5,
                FisherOpportunity::LowCalledCell { min_cell_count: 5 },
                FisherDecision::Decline,
            ),
            (
                "Firth on both inclusive ceilings",
                live,
                sparse_at(firth, &on_both_ceilings),
                skip_reason(firth, &on_both_ceilings),
            ),
            (
                "SPA on both inclusive ceilings",
                live,
                sparse_at(spa, &on_both_ceilings),
                skip_reason(spa, &on_both_ceilings),
            ),
            (
                "effective MAC over its ceiling",
                live,
                sparse_at(firth, &over_mac),
                FisherDecision::Decline,
            ),
            (
                "expected cell over its ceiling",
                live,
                sparse_at(firth, &over_emcc),
                FisherDecision::Decline,
            ),
            (
                "sparse route disabled",
                sparse_off,
                sparse_at(firth, &on_both_ceilings),
                FisherDecision::Decline,
            ),
            (
                "failed score test",
                live,
                FisherOpportunity::ScoreError,
                emit(None, FisherRoute::FailedFit),
            ),
            (
                "score computation with the sparse route off is still relabelled",
                sparse_off,
                FisherOpportunity::ScoreError,
                emit(None, FisherRoute::FailedFit),
            ),
            (
                "failed correction inside the ceilings",
                live,
                failed(&on_both_ceilings),
                emit(None, FisherRoute::FailedFit),
            ),
            (
                "failed correction outside the ceilings",
                live,
                failed(&over_mac),
                FisherDecision::Decline,
            ),
            (
                "failed correction with the sparse route off",
                sparse_off,
                failed(&on_both_ceilings),
                FisherDecision::Decline,
            ),
            (
                "no null model without the companion",
                live,
                no_null_model(FeScoreRowMode::Off),
                FisherDecision::Decline,
            ),
            (
                "no null model with the Always companion",
                live,
                no_null_model(FeScoreRowMode::Always),
                emit(None, FisherRoute::NoNullModel),
            ),
        ];

        let mut covered = [false; VARIANT_COUNT];
        for (name, rules, opportunity, expected) in cases {
            covered[variant_index(&opportunity)] = true;
            assert_eq!(rules.decide(opportunity), expected, "{name}");
        }
        assert!(
            covered.iter().all(|seen| *seen),
            "every opportunity needs a case: {covered:?}"
        );
    }

    #[test]
    fn sparse_correction_compares_the_row_effective_mac() {
        let alt_major = alt_major_table();
        assert!(alt_major.n_alt_alleles > alt_major.minor_allele_count());
        let FisherDecision::Emit {
            reason: Some(reason),
            route: FisherRoute::SparseCorrection,
        } = FisherHeadline::default().decide(FisherOpportunity::SparseCorrection {
            kind: CorrectionKind::Firth,
            table: &alt_major,
        })
        else {
            panic!("an ALT-major sparse row emits");
        };
        let detail = reason.to_error_details();
        assert!(
            detail.contains("firth skipped: effective MAC 2 <= --fet-max-mac 100"),
            "{detail}"
        );
    }

    #[test]
    fn default_rules_are_the_engine_defaults() {
        let rules = FisherHeadline::default();
        assert_eq!(
            rules.sparse_ceilings_for_test(),
            (
                crate::run::defaults::GWAS_FET_MAX_MAC,
                crate::run::defaults::GWAS_FET_MAX_EMCC
            )
        );
        assert_eq!(crate::run::defaults::GWAS_MIN_CELL_COUNT, 0);
    }

    #[test]
    fn the_declining_rule_set_declines_every_opportunity() {
        let rules = FisherHeadline::default()
            .with_min_cell_count(25)
            .declining_for_test();
        let sparse = table(1000, 30, 100);
        let mut covered = [false; VARIANT_COUNT];
        for opportunity in [
            FisherOpportunity::FewSamples,
            FisherOpportunity::LowCalledCell { min_cell_count: 0 },
            FisherOpportunity::SparseCorrection {
                kind: CorrectionKind::Firth,
                table: &sparse,
            },
            FisherOpportunity::ScoreError,
            FisherOpportunity::FailedFit { table: &sparse },
            FisherOpportunity::NoNullModel {
                companion: FeScoreRowMode::Always,
            },
        ] {
            covered[variant_index(&opportunity)] = true;
            assert_eq!(
                rules.decide(opportunity),
                FisherDecision::Decline,
                "{opportunity:?}"
            );
        }
        assert!(
            covered.iter().all(|seen| *seen),
            "every opportunity must decline: {covered:?}"
        );
    }
}
