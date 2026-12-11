//! Condition-level validation: term merging, contradictions, shadowing.

use std::collections::BTreeMap;

use super::{ComboValue, Condition, DroppedCondition, Term};
use crate::call_set::CallSet;
use crate::variant_key::VariantKey;

/// Merge terms on the same variant into one term holding the intersection of
/// their call sets. Disjoint call sets can never match, so they are an error,
/// and so is one site written in both orientations, which would escape that
/// check.
pub(super) fn normalize(
    index: usize,
    value: ComboValue,
    terms: Vec<(VariantKey, CallSet)>,
) -> Result<Condition, String> {
    let mut merged: BTreeMap<VariantKey, CallSet> = BTreeMap::new();
    for (variant, calls) in terms {
        let swapped = variant.swapped();
        if merged.contains_key(&swapped) {
            return Err(format!(
                "condition {index} names {swapped} and {variant}, the same site written in both \
                 orientations; write one orientation, for example {variant} with call {calls} \
                 as {swapped} with call {}",
                calls.mirrored()
            ));
        }
        let Some(prior) = merged.get(&variant).copied() else {
            merged.insert(variant, calls);
            continue;
        };
        let narrowed = prior.intersect(calls).ok_or_else(|| {
            format!(
                "condition {index} requires {variant} to be {prior} and also {calls}, so no \
                 sample can match; keep one term, or use one call set such as [1, 2] for \"either\""
            )
        })?;
        merged.insert(variant, narrowed);
    }
    Ok(Condition {
        value,
        terms: merged
            .into_iter()
            .map(|(variant, calls)| Term { variant, calls })
            .collect(),
    })
}

/// Drop every condition that an earlier kept condition always matches first:
/// each of the earlier condition's terms is implied by a term of the later one
/// on the same variant. Such a condition is never the first match under any
/// filling of missing calls, so dropping it is exact.
pub(super) fn prune_shadowed(
    conditions: Vec<Condition>,
) -> (Vec<Condition>, Vec<DroppedCondition>) {
    let mut kept: Vec<(u32, Condition)> = Vec::new();
    let mut dropped = Vec::new();
    for (position, condition) in (1u32..).zip(conditions) {
        match kept
            .iter()
            .find(|(_, earlier)| shadows(earlier, &condition))
        {
            Some((shadowed_by, _)) => dropped.push(DroppedCondition {
                condition: position,
                shadowed_by: *shadowed_by,
            }),
            None => kept.push((position, condition)),
        }
    }
    (kept.into_iter().map(|(_, c)| c).collect(), dropped)
}

fn shadows(earlier: &Condition, later: &Condition) -> bool {
    earlier.terms.iter().all(|e| {
        later
            .terms
            .iter()
            .any(|l| l.variant == e.variant && l.calls.is_subset_of(e.calls))
    })
}
