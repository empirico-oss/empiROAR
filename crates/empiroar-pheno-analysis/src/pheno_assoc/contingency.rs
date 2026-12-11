//! The 2x2 contingency table of a binary-predictor / binary-response pair, and
//! the separation verdict read off it.
//!
//! # Why counting is enough
//!
//! When both axes of a pair are 0/1, separation on the predictor column is a
//! property of the cross-tab alone: an **empty cell** means the predictor
//! perfectly predicts the response on that side, the likelihood is monotone in
//! the predictor's coefficient, and the MLE diverges to +/-inf. No finite Wald
//! estimate exists. That is visible from four counters -- no linear algebra, no
//! LP, and no iteration.
//!
//! This matters because the existing separation machinery cannot be reused here.
//! `empiroar_regression::covariate_preflight`'s `konis_separation_test` adds **one
//! LP constraint per sample** (450,939 at production cohort size), which is fine
//! once per response -- where the covariate preflight memoizes it -- and
//! catastrophic once per pair. The covariate preflight also screens `[1,
//! covariates]` only, so it never sees the predictor column at all, which is the
//! column that separates. The cross-tab closes exactly that blind spot at O(n)
//! counting cost, folded into a cohort walk the fitter already performs.
//!
//! # What this does and does not decide
//!
//! Only **complete** separation on the predictor column is decided here, because
//! only that has an exact combinatorial characterization. Quasi-separation (a cell
//! that is non-empty but very thin) also diverges in practice, but "thin enough"
//! is a numeric judgement with no exact threshold, and a wrong one would discard
//! real estimates. Thin cells are therefore *classified* (for cost attribution)
//! but never *rejected*; the iterative bail-out in `logistic_irls` is what stops
//! them cheaply.
//!
//! Separation induced by the *covariates* rather than the predictor is likewise
//! out of scope: it is not a function of this cross-tab, and it is what the
//! per-response covariate preflight already tests with its LP.
//!
//! # The other statistic read off this table
//!
//! The same four counters also carry a two-sided Fisher's exact p
//! ([`ContingencyTable::fisher_exact_p`]), which serves two distinct consumers: the
//! unconditional `fisher_p` result column, and one optional term of the preflight
//! gate. Those want different subsets of tables, so `pair_fitter` splits them into
//! `fisher_exact_p` (every table) and `gate_may_read_fisher_p` (which of those tables a
//! gate may act on). The gate's restriction exists because this is a *marginal*
//! association while the fit it gates is covariate-adjusted, so gating on it is
//! lossy by construction; see those two functions for the tradeoff and the
//! precedence rules that keep the gate off pairs the separation and degeneracy
//! verdicts own.

use empiroar_regression::{fisher_exact_two_sided, fisher_support_size, ContingencyCounts};

/// Counts of the four (predictor, response) combinations over a pair's
/// complete-case cohort.
///
/// Named fields rather than a `[u32; 4]`: the cells are not interchangeable and
/// the failure mode of an array is a silently transposed index, which would
/// invert the separation verdict rather than produce an obvious error.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ContingencyTable {
    /// predictor = 0, response = 0
    pub(crate) control_control: u32,
    /// predictor = 0, response = 1
    pub(crate) control_case: u32,
    /// predictor = 1, response = 0
    pub(crate) case_control: u32,
    /// predictor = 1, response = 1
    pub(crate) case_case: u32,
}

/// How separated a pair is, as read from its cross-tab.
///
/// Ordered by severity so cost attribution can bucket by it, and deliberately
/// *not* a bool: the two non-`None` cases have different consequences (one is
/// rejected, one is only measured), and collapsing them would invite treating
/// quasi-separation as inestimable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SeparationStatus {
    /// Every cell comfortably populated; the MLE is interior.
    None,
    /// No empty cell, but one is thin enough that the MLE is near the boundary
    /// and IRLS may need many iterations. Measured, never rejected.
    Quasi,
    /// An empty cell with both margins populated: the MLE diverges and no finite
    /// estimate exists. This is the class the pre-check rejects.
    Complete,
    /// A constant axis (an empty *margin*). Not separation: the existing
    /// constant-predictor / constant-response guards name this more precisely, so
    /// the pre-check defers to them.
    Degenerate,
}

/// Cell count below which a pair is classified [`SeparationStatus::Quasi`].
///
/// Diagnostic only -- it changes no estimate and gates no rejection, so it is a
/// reporting bucket rather than a numeric tolerance. Chosen because a cell in the
/// low single digits leaves the coefficient determined by a handful of samples,
/// which is where measured iteration counts start to climb.
const QUASI_SEPARATION_CELL: u32 = 5;

impl ContingencyTable {
    /// Tally one sample. Both axes are raw 0/1 (binary columns are never
    /// z-scored), so the 0.5 midpoint separates them exactly.
    #[inline]
    pub(crate) fn add(&mut self, predictor: f64, response: f64) {
        match (predictor > 0.5, response > 0.5) {
            (false, false) => self.control_control += 1,
            (false, true) => self.control_case += 1,
            (true, false) => self.case_control += 1,
            (true, true) => self.case_case += 1,
        }
    }

    /// The smallest of the four cells.
    #[inline]
    fn min_cell(self) -> u32 {
        self.control_control
            .min(self.control_case)
            .min(self.case_control)
            .min(self.case_case)
    }

    /// The separation verdict for this table.
    ///
    /// A constant axis is reported as [`SeparationStatus::Degenerate`] rather than
    /// `Complete`, so the cost histogram does not credit marginal degeneracies to
    /// the separated class that the pre-check acts on. Keeping the two apart is what
    /// makes "separated pairs carry N iterations" a statement about the pairs the
    /// pre-check actually rejects.
    #[inline]
    pub(crate) fn separation_status(self) -> SeparationStatus {
        if self.has_empty_margin() {
            return SeparationStatus::Degenerate;
        }
        match self.min_cell() {
            0 => SeparationStatus::Complete,
            n if n < QUASI_SEPARATION_CELL => SeparationStatus::Quasi,
            _ => SeparationStatus::None,
        }
    }

    /// Whether either axis is constant over the cohort, i.e. a whole **margin**
    /// is empty rather than a single cell.
    ///
    /// This is a marginal degeneracy, not separation, and the distinction matters
    /// for triage: an all-controls response is a `constant_response` (the column
    /// carries no signal at all in this cohort) and a one-valued predictor is a
    /// `constant_predictor`. Both are named precisely by the guards that already
    /// exist, and both would *also* show empty joint cells — so a separation check
    /// that ignored the margins would relabel them as `separation`, replacing a
    /// specific diagnosis with a vaguer one.
    #[inline]
    fn has_empty_margin(self) -> bool {
        let response_cases = self.control_case + self.case_case;
        let response_controls = self.control_control + self.case_control;
        let predictor_cases = self.case_control + self.case_case;
        let predictor_controls = self.control_control + self.control_case;
        response_cases == 0
            || response_controls == 0
            || predictor_cases == 0
            || predictor_controls == 0
    }

    /// Two-sided Fisher's exact p for this table.
    ///
    /// The kernel lives in `empiroar-regression` because the GWAS score path needs
    /// it too and the two crates are siblings. The mapping from named cells to its
    /// argument positions lives *here*, on the type that owns the names, so a
    /// transposition would have to be introduced in the one place the four cells
    /// are documented rather than at each call site.
    ///
    /// Orientation is irrelevant to the value — the two-sided p is invariant under
    /// row swap, column swap, and transpose — but the mapping is pinned by test
    /// anyway, because a *wrong* mapping that happened to be a valid orientation
    /// would be invisible.
    ///
    /// Cannot panic: [`ContingencyCounts`] refuses a table the `i32` kernel cannot
    /// represent, and this cohort's cells sum to `n_samples`, far below that bound.
    /// The `unwrap_or(1.0)` is unreachable and degrades to "no evidence of
    /// association" rather than a panic in a rayon worker if it ever were not.
    pub(crate) fn fisher_exact_p(self) -> f64 {
        ContingencyCounts::new(
            self.control_control,
            self.control_case,
            self.case_control,
            self.case_case,
        )
        .map(fisher_exact_two_sided)
        .unwrap_or(1.0)
    }

    /// The size of the hypergeometric support the Fisher kernel walks for this
    /// table, which bounds its loop count.
    ///
    /// Exposed for cost attribution only: the kernel's cost is not a per-table
    /// constant but scales with the margins, and `fisher_seconds / support` is the
    /// ns-per-iteration figure that would justify (or refuse) a support cap.
    ///
    /// Not `cfg`-gated even though only the profiling build consumes it. Gating it
    /// would put a `cfg` at the call site in `pair_fitter`, which is exactly what
    /// `pheno_assoc::profiling`'s ZST-when-disabled design exists to prevent; in a
    /// default build `record_fisher` is an `#[inline(always)]` no-op, so this
    /// computation is dead and the optimizer drops it.
    pub(crate) fn fisher_support(self) -> u32 {
        ContingencyCounts::new(
            self.control_control,
            self.control_case,
            self.case_control,
            self.case_case,
        )
        .map(fisher_support_size)
        .unwrap_or(0)
    }

    /// Which cell is empty, phrased for a human reading a failure row.
    ///
    /// Returns `None` when nothing is empty, **and** when the emptiness is a
    /// constant axis rather than genuine separation (see [`Self::has_empty_margin`])
    /// — those keep their existing, more specific diagnosis.
    ///
    /// The wording names the *observed* combination that is absent, because that is
    /// what a triage reader needs to check against the source columns -- "the MLE
    /// diverges" tells them nothing actionable.
    pub(crate) fn empty_cell_detail(self) -> Option<String> {
        if self.has_empty_margin() {
            return None;
        }
        let (label, other) = if self.case_case == 0 {
            ("predictor = 1", "response = 1")
        } else if self.case_control == 0 {
            ("predictor = 1", "response = 0")
        } else if self.control_case == 0 {
            ("predictor = 0", "response = 1")
        } else if self.control_control == 0 {
            ("predictor = 0", "response = 0")
        } else {
            return None;
        };
        Some(format!(
            "no sample has {label} and {other} (2x2 counts: \
             p0r0={}, p0r1={}, p1r0={}, p1r1={}); the predictor perfectly \
             separates the response, so the maximum-likelihood estimate diverges",
            self.control_control, self.control_case, self.case_control, self.case_case,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a table from `(predictor, response)` sample pairs, exercising `add`
    /// rather than setting fields, so the midpoint split is covered too.
    fn tally(samples: &[(f64, f64)]) -> ContingencyTable {
        let mut table = ContingencyTable::default();
        for &(p, r) in samples {
            table.add(p, r);
        }
        table
    }

    #[test]
    fn each_sample_lands_in_its_own_cell() {
        let table = tally(&[
            (0.0, 0.0),
            (0.0, 1.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 0.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (1.0, 1.0),
            (1.0, 1.0),
            (1.0, 1.0),
        ]);
        assert_eq!(
            table,
            ContingencyTable {
                control_control: 1,
                control_case: 2,
                case_control: 3,
                case_case: 4,
            },
            "a transposed index would swap two of these counts and silently \
             invert the separation verdict"
        );
    }

    /// The cells must not be interchangeable: each of the four, emptied on its
    /// own, is complete separation. A verdict that only checked one diagonal
    /// would pass a two-cell test and fail here.
    #[test]
    fn any_single_empty_cell_is_complete_separation() {
        let populated = 100u32;
        let tables = [
            ContingencyTable {
                control_control: 0,
                control_case: populated,
                case_control: populated,
                case_case: populated,
            },
            ContingencyTable {
                control_control: populated,
                control_case: 0,
                case_control: populated,
                case_case: populated,
            },
            ContingencyTable {
                control_control: populated,
                control_case: populated,
                case_control: 0,
                case_case: populated,
            },
            ContingencyTable {
                control_control: populated,
                control_case: populated,
                case_control: populated,
                case_case: 0,
            },
        ];
        for table in tables {
            assert_eq!(
                table.separation_status(),
                SeparationStatus::Complete,
                "an empty cell anywhere means the MLE diverges: {table:?}"
            );
            assert!(
                table.empty_cell_detail().is_some(),
                "a complete-separation verdict must be explainable: {table:?}"
            );
        }
    }

    #[test]
    fn a_fully_populated_table_is_not_separated() {
        let table = tally(&[
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 1.0),
        ]);
        assert_eq!(table.separation_status(), SeparationStatus::None);
        assert_eq!(
            table.empty_cell_detail(),
            None,
            "there is no empty cell to explain"
        );
    }

    /// The quasi band is diagnostic only. Pinned at both edges so the boundary
    /// cannot drift silently: it decides which bucket a pair is *counted* in, and
    /// a shift would move pairs between reported categories.
    #[test]
    fn the_quasi_band_is_bounded_by_zero_below_and_the_threshold_above() {
        let table_with_min = |min: u32| ContingencyTable {
            control_control: 1_000,
            control_case: 1_000,
            case_control: 1_000,
            case_case: min,
        };
        assert_eq!(
            table_with_min(0).separation_status(),
            SeparationStatus::Complete,
            "zero is complete, not quasi"
        );
        for min in 1..QUASI_SEPARATION_CELL {
            assert_eq!(
                table_with_min(min).separation_status(),
                SeparationStatus::Quasi,
                "a cell of {min} is thin but estimable"
            );
        }
        assert_eq!(
            table_with_min(QUASI_SEPARATION_CELL).separation_status(),
            SeparationStatus::None,
            "at the threshold the pair is ordinary"
        );
    }

    /// A thin cell must never be rejected: only `Complete` carries an
    /// explanation, because only `Complete` refuses to produce an estimate.
    /// Conflating the two would discard real estimates from small-cell pairs.
    #[test]
    fn quasi_separation_is_measured_but_never_rejectable() {
        let table = ContingencyTable {
            control_control: 400_000,
            control_case: 6_000,
            case_control: 6_000,
            case_case: 1,
        };
        assert_eq!(table.separation_status(), SeparationStatus::Quasi);
        assert_eq!(
            table.empty_cell_detail(),
            None,
            "a populated table has no empty cell, so nothing here can reject it"
        );
    }

    /// The 0.5 midpoint is the documented separator, and binary columns reach
    /// here un-z-scored. Values either side of it must classify accordingly.
    #[test]
    fn the_midpoint_splits_zero_from_one() {
        let table = tally(&[(0.0, 1.0), (1.0, 0.0)]);
        assert_eq!(table.control_case, 1);
        assert_eq!(table.case_control, 1);
        assert_eq!(table.control_control, 0);
        assert_eq!(table.case_case, 0);
    }

    /// An empty table has empty margins, so it is a marginal degeneracy rather
    /// than separation. Reachable only below the min-samples gate, which rejects
    /// first; pinned so the interaction is deliberate rather than incidental.
    #[test]
    fn an_empty_table_is_a_marginal_degeneracy_not_separation() {
        let table = ContingencyTable::default();
        assert_eq!(table.separation_status(), SeparationStatus::Degenerate);
        assert_eq!(table.empty_cell_detail(), None);
    }

    /// A **constant axis** empties a whole margin, not just a cell. It must keep
    /// its existing, more specific diagnosis (`constant_response` /
    /// `constant_predictor`) rather than being relabelled `separation`.
    ///
    /// This is a real regression caught by an A/B run against the BT matrix: one
    /// row moved `constant_response -> separation`, trading a precise diagnosis
    /// ("this column has no cases in this cohort") for a vaguer one.
    #[test]
    fn a_constant_axis_defers_to_the_existing_degeneracy_guards() {
        // All-controls response: both response cells on the case side are empty.
        let constant_response = ContingencyTable {
            control_control: 900,
            control_case: 0,
            case_control: 100,
            case_case: 0,
        };
        // One-valued predictor: the whole predictor=1 margin is empty.
        let constant_predictor = ContingencyTable {
            control_control: 900,
            control_case: 100,
            case_control: 0,
            case_case: 0,
        };
        for (label, table) in [
            ("constant response", constant_response),
            ("constant predictor", constant_predictor),
        ] {
            assert_eq!(
                table.separation_status(),
                SeparationStatus::Degenerate,
                "{label} is a marginal degeneracy, not separation"
            );
            assert_eq!(
                table.empty_cell_detail(),
                None,
                "{label} must not be rejected as separation, or a specific \
                 diagnosis is replaced by a vaguer one"
            );
        }
    }

    /// The discriminating case for the margin rule: genuine separation *also* has
    /// empty cells, so the rule must not suppress it. Both margins populated, one
    /// cell empty => still `Complete`.
    #[test]
    fn genuine_separation_survives_the_empty_margin_rule() {
        let table = ContingencyTable {
            control_control: 900,
            control_case: 100,
            case_control: 50,
            case_case: 0,
        };
        // Every margin is non-empty...
        assert!(table.control_case + table.case_case > 0, "response cases");
        assert!(
            table.control_control + table.case_control > 0,
            "response controls"
        );
        assert!(table.case_control + table.case_case > 0, "predictor cases");
        assert!(
            table.control_control + table.control_case > 0,
            "predictor controls"
        );
        // ...yet one cell is empty, which is exactly the condition to reject.
        assert_eq!(table.separation_status(), SeparationStatus::Complete);
        assert!(table.empty_cell_detail().is_some());
    }

    /// The four named cells must reach the Fisher kernel in the positions it
    /// expects. Orientation does not change a two-sided Fisher p (it is invariant
    /// under row swap, column swap, and transpose), which is exactly why a *wrong*
    /// mapping would be invisible unless pinned against an independently-computed
    /// value.
    ///
    /// Reference values from scipy `fisher_exact`, which shares no code with the
    /// Lanczos kernel here.
    #[test]
    fn the_four_named_cells_map_onto_the_fisher_kernels_argument_positions() {
        // scipy.stats.fisher_exact([[10, 20], [30, 40]])[1] = 0.5044757698516285
        let table = ContingencyTable {
            control_control: 10,
            control_case: 20,
            case_control: 30,
            case_case: 40,
        };
        let p = table.fisher_exact_p();
        assert!(
            (p - 0.504_475_769_851_628_5).abs() < 1e-12,
            "expected the scipy reference 0.5044757698516285, got {p}"
        );

        // A strongly associated table, where a transposed mapping would be far off
        // rather than coincidentally close.
        // scipy.stats.fisher_exact([[900, 100], [100, 900]])[1] = 4.03e-321.
        let associated = ContingencyTable {
            control_control: 900,
            control_case: 100,
            case_control: 100,
            case_case: 900,
        };
        assert!(
            associated.fisher_exact_p() < 1e-300,
            "a near-perfect association must produce a vanishing p: {}",
            associated.fisher_exact_p()
        );
    }

    /// A constant axis empties a whole margin, collapsing the hypergeometric
    /// support to one point, where the kernel returns exactly `p = 1.0`.
    ///
    /// `1.0` is the correct *descriptive* answer for a column with no contrast, and
    /// `fisher_p` reports it. What it must not do is reach a **gate**: `1.0 >=` every
    /// possible threshold, so a gate reading it would relabel **every** constant-axis
    /// pair `preflight_screened` and destroy the specific `constant_response` /
    /// `constant_predictor` diagnosis. That is why `gate_may_read_fisher_p` consults
    /// `separation_status` and `fisher_exact_p` does not — the same number, asked two
    /// different questions.
    #[test]
    fn a_constant_axis_yields_a_fisher_p_of_exactly_one_which_is_why_no_gate_may_read_it() {
        let constant_response = ContingencyTable {
            control_control: 900,
            control_case: 0,
            case_control: 100,
            case_case: 0,
        };
        let constant_predictor = ContingencyTable {
            control_control: 900,
            control_case: 100,
            case_control: 0,
            case_case: 0,
        };
        for (label, table) in [
            ("constant response", constant_response),
            ("constant predictor", constant_predictor),
        ] {
            assert_eq!(
                table.fisher_exact_p(),
                1.0,
                "{label}: a single-point support gives exactly 1"
            );
            assert_eq!(
                table.separation_status(),
                SeparationStatus::Degenerate,
                "{label}: and the status is what keeps the gate off it"
            );
        }
    }

    /// The executable form of the precedence argument: on a **separated** table the
    /// two-sided Fisher p is bimodal, decided by which side the empty cell sits on.
    ///
    /// So a gate that ran before the separation verdict would give one statistical
    /// condition two different `error_kind`s purely by orientation — the first table
    /// below would be declined as uninteresting, the last would pass and then be
    /// rejected as separated. That is precisely the inconsistency
    /// `separation_precheck` was written to eliminate, which is why separation wins
    /// unconditionally and wins *before* the gate is consulted.
    ///
    /// This is also the justification for the *interpretation caveat* on the
    /// reported `fisher_p`: the column is populated on a separated row, and these
    /// two tables are why it must be read as "which side is the empty cell on"
    /// rather than as evidence of an estimable association. The row makes that
    /// checkable via `error_kind` and the four counts.
    ///
    /// Reference values from scipy `fisher_exact`.
    #[test]
    fn a_completely_separated_table_can_carry_either_a_significant_or_a_null_fisher_p() {
        let uninteresting = ContingencyTable {
            control_control: 0,
            control_case: 1,
            case_control: 100,
            case_case: 900,
        };
        let overwhelming = ContingencyTable {
            control_control: 100,
            control_case: 100,
            case_control: 0,
            case_case: 900,
        };
        for (label, table) in [
            ("uninteresting", uninteresting),
            ("overwhelming", overwhelming),
        ] {
            assert_eq!(
                table.separation_status(),
                SeparationStatus::Complete,
                "{label}: both tables are the same statistical condition"
            );
        }
        assert_eq!(
            uninteresting.fisher_exact_p(),
            1.0,
            "an empty cell on the uninteresting side reads as no association"
        );
        assert!(
            overwhelming.fisher_exact_p() < 1e-80,
            "the same condition, mirrored, reads as overwhelming: {}",
            overwhelming.fisher_exact_p()
        );
    }

    /// The support size must track the table's margins, since it is the only thing
    /// that makes the kernel's per-pair cost projectable to another cohort size.
    #[test]
    fn the_support_size_grows_with_the_cohort_at_fixed_proportions() {
        let mut previous = 0;
        for scale in [1u32, 10, 100] {
            let table = ContingencyTable {
                control_control: 874 * scale,
                control_case: 26 * scale,
                case_control: 78 * scale,
                case_case: 22 * scale,
            };
            let support = table.fisher_support();
            assert!(
                support > previous,
                "scale {scale}: the kernel's loop count is not a per-table \
                 constant, so a cost model that assumed one would be wrong \
                 ({support} <= {previous})"
            );
            previous = support;
        }
    }

    /// The detail must name the cell that is actually empty, not the first cell
    /// checked, or triage is sent to the wrong column.
    #[test]
    fn the_detail_names_the_empty_cell_and_carries_the_counts() {
        let table = ContingencyTable {
            control_control: 10,
            control_case: 0,
            case_control: 20,
            case_case: 30,
        };
        let detail = table.empty_cell_detail().expect("separated");
        assert!(
            detail.contains("predictor = 0") && detail.contains("response = 1"),
            "must name the empty (p0, r1) cell: {detail}"
        );
        assert!(
            detail.contains("p0r0=10")
                && detail.contains("p0r1=0")
                && detail.contains("p1r0=20")
                && detail.contains("p1r1=30"),
            "all four counts travel with the row so the verdict is checkable: {detail}"
        );
    }
}
