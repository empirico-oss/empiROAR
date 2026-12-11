//! Bind and evaluate every combo, in parallel across combos.

use rayon::prelude::*;

use crate::resolver::SwappedTerm;
use crate::{
    CallTable, Combo, ComboPlan, ComboStatus, ComboValues, ConditionWalk, Resolution, SkipReason,
    ValueCounts,
};

/// What evaluating one combo produced.
pub(super) struct ComboOutcome<'p> {
    pub(super) combo: &'p Combo,
    pub(super) swaps: Vec<SwappedTerm>,
    pub(super) result: Result<(ComboValues, ValueCounts), SkipReason>,
}

/// One combo per rayon task: a single large combo stays on one thread, and
/// the table is shared read-only. Output order is plan order.
pub(super) fn evaluate_all<'p>(
    plan: &'p ComboPlan,
    resolution: &Resolution,
    table: &CallTable,
    walk: ConditionWalk,
) -> Vec<ComboOutcome<'p>> {
    plan.combos()
        .par_iter()
        .map(|combo| ComboOutcome {
            combo,
            swaps: resolution.swaps_in(combo),
            result: resolution.bind(combo, table).map(|resolved| {
                let values = walk.evaluate(&resolved);
                let counts = values.counts();
                (values, counts)
            }),
        })
        .collect()
}

impl ComboOutcome<'_> {
    pub(super) fn status(&self) -> ComboStatus {
        match &self.result {
            Ok((_, counts)) => ComboStatus::Evaluated(*counts),
            Err(reason) => ComboStatus::Skipped(reason.clone()),
        }
    }
}
