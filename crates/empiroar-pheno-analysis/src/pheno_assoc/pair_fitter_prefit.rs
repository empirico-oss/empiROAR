//! Separation pre-check and Fisher-gate helpers decided before a pair is fitted.
//!
//! These read the 2x2 cross-tab only. They do not enter IRLS or change the
//! regression that runs when the pair is not separated.

use crate::pheno_assoc::contingency::{ContingencyTable, SeparationStatus};
use crate::pheno_assoc::profiling::PairPhaseNanos;

/// Reject a binary-binary pair whose cross-tab shows complete separation, before
/// IRLS is entered at all.
///
/// # Why this is not merely a speedup
///
/// An empty cell means the likelihood is monotone in the predictor's coefficient,
/// so the MLE is at +/-inf and **no finite Wald estimate exists**. IRLS discovers
/// this the expensive way, and then — because `logistic_irls` accepts the
/// iteration cap as success whenever the weights have not collapsed — returns
/// `Ok` holding an arbitrary point along the diverging path. Measured on a
/// separated pair at production shape (n=200k, 6,518 cases, p=10):
///
/// ```text
/// 50 iterations, then: beta = -23.17  se = 1238.63  z = -0.019  p = 0.985
/// ```
///
/// That row reads as a clean null result. Its only tell is an `se` in the
/// thousands, which nothing surfaces. So the pre-check both saves up to `MAX_ITER`
/// passes over the cohort *and* replaces a spurious "tested, no association" with
/// a labelled failure — the same defect class as the earlier fix, on a route it did not
/// cover.
///
/// # Why `PerfectSeparation` rather than a new error kind
///
/// The condition already has a name in this codebase, and the current handling of it
/// is internally inconsistent. Both of these are complete separation on the
/// predictor column:
///
/// | cross-tab | current outcome |
/// |---|---|
/// | predictor is 1 only on controls | `Ok` at the cap: bogus estimate, `p ~ 1` |
/// | predictor is identical to the response | `Err(PerfectSeparation)` |
///
/// Weight collapse catches the second and misses the first. Reusing
/// `PerfectSeparation` makes the two agree, on the one that is right, and routes
/// the row through the *existing* `fallback_is_eligible` policy. Fallback off
/// yields `separation` with null estimates. Fallback on yields
/// `logistic_ols_fallback`: numerics are withheld when that OLS fit is
/// numerically exact, and reported when it still has residual error.
/// A new error kind would instead invent a second policy for one condition.
///
/// Returns `None` — and costs one `Option` branch — for every pair that is not
/// binary-on-binary, or whose table is fully populated.
#[inline]
pub(crate) fn separation_precheck(
    contingency: Option<ContingencyTable>,
) -> Option<empiroar_regression::RegressionError> {
    let detail = contingency?.empty_cell_detail()?;
    Some(empiroar_regression::RegressionError::PerfectSeparation(
        detail,
    ))
}

/// Two-sided Fisher's exact p for a pair's 2x2 — the **reported** `fisher_p`
/// column.
///
/// Computed for every binary-on-binary pair regardless of the table's shape and
/// of whether any gate is configured, so `fisher_p` is a plain descriptive column
/// rather than a record of what a screen happened to do. Measured cost: 13.7 ns
/// per support iteration, 0.09% of a fit.
///
/// `None` in exactly one case: **there is no table**, because an axis is
/// quantitative. Manufacturing one by thresholding a continuous column at 0.5
/// would report a statistic about a dichotomization nobody asked for, and there is
/// no other value that could stand in.
///
/// # Why the degenerate shapes are reported rather than withheld
///
/// Two table shapes carry a p that is easy to misread, and both are withheld
/// from this column for reasons that are properly *gate* concerns (see
/// [`gate_may_read_fisher_p`]):
///
/// - **Complete separation**: the two-sided p is bimodal on a table with an empty
///   cell — `(0,1,100,900)` gives exactly 1.0 while `(100,100,0,900)` gives
///   6.4e-86 — so its value says which side the empty cell sits on rather than
///   whether the association is estimable. That is an interpretation caveat, and
///   the row already carries what is needed to apply it: `error_kind = separation`
///   plus the four case/control counts. A null carried strictly less information.
/// - **A constant axis**: an empty *margin* collapses the hypergeometric support
///   to a single point where the kernel returns exactly 1.0. `1.0` is the correct
///   descriptive answer for a column with no contrast; what it must not do is
///   reach a gate, and that is enforced at the gate.
///
/// So the reported column has one rule and the gate has another, and neither has
/// to reason about the other's cases.
#[inline]
pub(crate) fn fisher_exact_p(contingency: Option<ContingencyTable>) -> Option<f64> {
    contingency.map(ContingencyTable::fisher_exact_p)
}

/// Whether a **preflight gate** may act on this table's Fisher p at all.
///
/// This carries the eligibility rule the reported column shares, pointed
/// only at [`GateStatistics`]. The split is mandatory, not stylistic:
///
/// - **A constant-axis pair reaches the gate.** An empty margin is a marginal
///   degeneracy rather than separation, so `empty_cell_detail` returns `None`,
///   `separation_precheck` yields `None`, and the gate *is* consulted. Its Fisher p
///   is exactly `1.0`, and `1.0 >= T` for every threshold — so gating on the
///   reported value would reclassify **every** constant-axis pair from
///   `constant_response` / `constant_predictor` to `preflight_screened`, replacing
///   a precise diagnosis with a vaguer one.
/// - **A separated pair's p is bimodal**, so a gate reading it would give one
///   statistical condition two dispositions decided purely by which side the empty
///   cell sits on. (Unreachable in practice — [`PairFitter::prefit_verdicts`]
///   short-circuits the gate on separation — so this arm is belt-and-braces.)
///
/// Quasi-separation *is* gateable: a thin cell still has a finite MLE, so such a
/// pair is an ordinary estimate whose Fisher p means what it says.
///
/// # Why a predicate rather than a second p-value
///
/// Eligibility is a property of the table's **shape**, not of the value, so the
/// caller applies this to the p [`fisher_exact_p`] already produced
/// (`fisher_p.filter(..)`). Returning an `Option<f64>` instead would either walk the
/// kernel a second time — doubling the column's measured cost to compute a number
/// that must equal the one already in hand — or take the computed p as a parameter,
/// giving one function two arguments that are required to agree. A `bool` makes a
/// mismatch unrepresentable.
#[inline]
pub(crate) fn gate_may_read_fisher_p(contingency: Option<ContingencyTable>) -> bool {
    match contingency.map(ContingencyTable::separation_status) {
        Some(SeparationStatus::None | SeparationStatus::Quasi) => true,
        Some(SeparationStatus::Complete | SeparationStatus::Degenerate) | None => false,
    }
}

/// [`fisher_exact_p`] with the kernel walk credited to its own phase counter.
///
/// The attribution lives here rather than at each call site so both routes that
/// report the column (the min-samples early return and
/// [`PairFitter::prefit_verdicts`]) contribute to the same measurement. Missing one
/// would leave `fisher_seconds / fisher_support_total` — the ns-per-iteration
/// constant that decides whether a support cap is warranted — quietly wrong.
#[inline]
pub(crate) fn measured_fisher_p(
    contingency: Option<ContingencyTable>,
    phases: &mut PairPhaseNanos,
) -> Option<f64> {
    let guard = PairPhaseNanos::start();
    let fisher_p = fisher_exact_p(contingency);
    // Support size rides along so `fisher_ns / support` gives the ns-per-iteration
    // constant; zero when no table was walked.
    phases.record_fisher(
        guard,
        contingency.map_or(0, ContingencyTable::fisher_support),
    );
    fisher_p
}
