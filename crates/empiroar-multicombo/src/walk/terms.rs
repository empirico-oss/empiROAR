//! Term operands of one combo, applied without building per-combo unions.
//!
//! Every term bitmap is "inside" or "outside" a union of a variant's slots
//! (hets, encoded_homs, missings), so complements are never materialized:
//! an outside operand is applied with `andnot`, one slot at a time. An inside
//! union is built only as the chain's first operand, and dropped with the
//! chain; later inside unions are the slots each intersected with the running
//! result. A call-0 term is the exception: its two unions are cached on the
//! variant for the whole run, so only variants a call-0 term references pay
//! for extra bitmaps.

use croaring::Bitmap;

use crate::call_set::CallSet;
use crate::call_table::VariantCalls;
use crate::resolved::ResolvedTerm;

const HETS: u8 = 0b001;
const HOMS: u8 = 0b010;
const MISSING: u8 = 0b100;
const CARRIERS: u8 = HETS | HOMS;
const CARRIERS_OR_MISSING: u8 = CARRIERS | MISSING;

/// The two AND chains of a condition.
#[derive(Debug, Clone, Copy)]
pub(super) enum Chain {
    /// T(t): samples whose call is in the set.
    Match,
    /// NF(t) = T(t) | missing: samples for which the term is not false.
    NotFalse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Within,
    Outside,
}

/// Inside or outside a non-empty slot union. The spec refuses the full call
/// set, the one set whose not-false operand would be unconstrained.
fn shape(calls: CallSet, chain: Chain) -> (Side, u8) {
    debug_assert!(!calls.is_full());
    let selected =
        if calls.contains(1) { HETS } else { 0 } | if calls.contains(2) { HOMS } else { 0 };
    match (calls.contains(0), chain) {
        (false, Chain::Match) => (Side::Within, selected),
        (false, Chain::NotFalse) => (Side::Within, selected | MISSING),
        (true, Chain::Match) => (Side::Outside, (CARRIERS & !selected) | MISSING),
        (true, Chain::NotFalse) => (Side::Outside, CARRIERS & !selected),
    }
}

pub(super) struct TermBitmaps<'c, 't> {
    variants: &'c [&'t VariantCalls],
}

impl<'c, 't> TermBitmaps<'c, 't> {
    pub(super) fn new(variants: &'c [&'t VariantCalls]) -> Self {
        Self { variants }
    }

    /// `start` restricted by every term in `chain`: inside operands first,
    /// smallest first, stopping as soon as the result is empty.
    pub(super) fn chain(&self, start: &Bitmap, terms: &[ResolvedTerm], chain: Chain) -> Bitmap {
        let mut operands: Vec<Operand<'t>> =
            terms.iter().map(|term| self.operand(term, chain)).collect();
        operands.sort_by_cached_key(Operand::order);
        apply(start, &operands)
    }

    fn operand(&self, term: &ResolvedTerm, chain: Chain) -> Operand<'t> {
        let calls = self.variants[term.variant];
        let (side, slots) = shape(term.calls, chain);
        let bitmaps = match (side, slots) {
            (Side::Outside, CARRIERS) => vec![calls.carriers()],
            (Side::Outside, CARRIERS_OR_MISSING) => vec![calls.carriers_or_missing()],
            _ => [
                (HETS, calls.hets()),
                (HOMS, calls.encoded_homs()),
                (MISSING, calls.missings()),
            ]
            .into_iter()
            .filter(|&(bit, _)| slots & bit != 0)
            .map(|(_, bitmap)| bitmap)
            .collect(),
        };
        Operand { side, bitmaps }
    }
}

/// One term: inside or outside the union of `bitmaps`, which are disjoint.
struct Operand<'t> {
    side: Side,
    bitmaps: Vec<&'t Bitmap>,
}

impl Operand<'_> {
    /// Inside operands first, smallest first; then outside, largest first.
    fn order(&self) -> (u8, u64) {
        let cardinality = self.bitmaps.iter().map(|b| b.cardinality()).sum::<u64>();
        match self.side {
            Side::Within => (0, cardinality),
            Side::Outside => (1, u64::MAX - cardinality),
        }
    }

    fn restrict(&self, acc: &mut Bitmap) {
        match (self.side, self.bitmaps.as_slice()) {
            (Side::Within, [one]) => acc.and_inplace(one),
            (Side::Within, many) => *acc = within(acc, many),
            (Side::Outside, all) => all.iter().for_each(|b| acc.andnot_inplace(b)),
        }
    }
}

/// `acc & (b0 | b1 | ...)` without building the union.
fn within(acc: &Bitmap, bitmaps: &[&Bitmap]) -> Bitmap {
    let mut out = Bitmap::new();
    for bitmap in bitmaps {
        out.or_inplace(&bitmap.and(acc));
    }
    out
}

fn apply(start: &Bitmap, operands: &[Operand<'_>]) -> Bitmap {
    let (mut acc, rest) = match operands.split_first() {
        Some((first, rest)) if first.side == Side::Within => {
            let mut acc = Bitmap::fast_or(&first.bitmaps);
            acc.and_inplace(start);
            (acc, rest)
        }
        _ => (start.clone(), operands),
    };
    for operand in rest {
        if acc.is_empty() {
            break;
        }
        operand.restrict(&mut acc);
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(calls: &[u8]) -> CallSet {
        CallSet::from_calls(calls.iter().copied()).unwrap()
    }

    #[test]
    fn shapes_follow_the_slot_algebra() {
        assert_eq!(shape(set(&[1]), Chain::Match), (Side::Within, HETS));
        assert_eq!(
            shape(set(&[1]), Chain::NotFalse),
            (Side::Within, HETS | MISSING)
        );
        assert_eq!(
            shape(set(&[0]), Chain::Match),
            (Side::Outside, CARRIERS_OR_MISSING)
        );
        assert_eq!(shape(set(&[0]), Chain::NotFalse), (Side::Outside, CARRIERS));
        assert_eq!(shape(set(&[0, 1]), Chain::NotFalse), (Side::Outside, HOMS));
        assert_eq!(
            shape(set(&[0, 2]), Chain::Match),
            (Side::Outside, HETS | MISSING)
        );
    }
}
