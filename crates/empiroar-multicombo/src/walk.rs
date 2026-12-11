//! Bitmap evaluation of one resolved combo under a missing-call policy.

#[cfg(test)]
mod bench_tests;
#[cfg(test)]
mod oracle_tests;
mod terms;
#[cfg(test)]
mod tests;

use croaring::Bitmap;
use empiroar_core::ETXRoaringGenotype;

use crate::resolved::{ResolvedCombo, ResolvedCondition};
use crate::spec::ComboValue;
use terms::{Chain, TermBitmaps};

/// How a missing call at a referenced variant affects a sample's value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MissingPolicy {
    /// A missing call makes its term unknown. Every condition not ruled out
    /// before the sample's first definite match adds its value as a candidate,
    /// and that match or the default adds one more; disagreeing candidates
    /// give null. Conservative: never a wrong value, sometimes a needless null.
    #[default]
    NullIfAmbiguous,
    /// `default_value` whenever any referenced variant is missing (Glow parity).
    DefaultIfAnyMissing,
}

/// The `--missing-policy` spelling, shared by the CLI, Python and the sidecar.
impl MissingPolicy {
    /// Every policy, in `--missing-policy` help order.
    pub const ALL: [Self; 2] = [Self::NullIfAmbiguous, Self::DefaultIfAnyMissing];

    /// The CLI spelling.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::NullIfAmbiguous => "null-if-ambiguous",
            Self::DefaultIfAnyMissing => "default-if-any-missing",
        }
    }
}

impl std::fmt::Display for MissingPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

impl std::str::FromStr for MissingPolicy {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|policy| policy.label() == raw)
            .ok_or_else(|| {
                let expected = Self::ALL.map(|policy| format!("'{policy}'"));
                format!(
                    "unknown missing policy '{raw}'; expected {}",
                    expected.join(" or ")
                )
            })
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ConditionWalk {
    policy: MissingPolicy,
}

impl ConditionWalk {
    pub(crate) fn new(policy: MissingPolicy) -> Self {
        Self { policy }
    }

    /// One pass over the conditions in priority order. Each condition costs at
    /// most two AND chains; nothing iterates over samples.
    pub(crate) fn evaluate(&self, combo: &ResolvedCombo<'_>) -> ComboValues {
        let terms = TermBitmaps::new(combo.variants());
        let forced = self.forced_default(combo);
        let mut open = Bitmap::from_range(0..combo.n_samples());
        open.andnot_inplace(&forced);
        let mut candidates = Candidates::default();
        for condition in combo.conditions() {
            if open.is_empty() {
                break;
            }
            self.step(&terms, condition, &mut open, &mut candidates);
        }
        open.or_inplace(&forced);
        candidates.resolve(combo.default_value(), &open, combo.n_samples())
    }

    /// Samples sent straight to the default, before any condition.
    fn forced_default(&self, combo: &ResolvedCombo<'_>) -> Bitmap {
        let mut forced = Bitmap::new();
        if self.policy == MissingPolicy::DefaultIfAnyMissing {
            for variant in combo.variants() {
                forced.or_inplace(variant.missings());
            }
        }
        forced
    }

    fn step(
        &self,
        terms: &TermBitmaps<'_, '_>,
        condition: &ResolvedCondition,
        open: &mut Bitmap,
        candidates: &mut Candidates,
    ) {
        match self.policy {
            // Open samples have no missing call, so not-false equals match.
            MissingPolicy::DefaultIfAnyMissing => {
                let matched = terms.chain(open, &condition.terms, Chain::Match);
                candidates.add(condition.value, &matched);
                open.andnot_inplace(&matched);
            }
            MissingPolicy::NullIfAmbiguous => {
                let not_false = terms.chain(open, &condition.terms, Chain::NotFalse);
                if not_false.is_empty() {
                    return;
                }
                let matched = terms.chain(&not_false, &condition.terms, Chain::Match);
                candidates.add(condition.value, &not_false);
                open.andnot_inplace(&matched);
            }
        }
    }
}

/// Samples that may take each value, indexed by value.
#[derive(Default)]
struct Candidates([Bitmap; 3]);

impl Candidates {
    fn add(&mut self, value: ComboValue, samples: &Bitmap) {
        self.0[usize::from(value.get())].or_inplace(samples);
    }

    /// Add the fallthrough samples' default, then null every sample whose
    /// candidates disagree.
    fn resolve(
        mut self,
        default: Option<ComboValue>,
        fallthrough: &Bitmap,
        n_samples: u32,
    ) -> ComboValues {
        let mut conflict = match default {
            Some(value) => {
                self.add(value, fallthrough);
                Bitmap::new()
            }
            None => fallthrough.clone(),
        };
        let [zero, mut one, mut two] = self.0;
        conflict.or_inplace(&zero.and(&one));
        conflict.or_inplace(&zero.and(&two));
        conflict.or_inplace(&one.and(&two));
        one.andnot_inplace(&conflict);
        two.andnot_inplace(&conflict);
        ComboValues {
            hets: one,
            encoded_homs: two,
            missings: conflict,
            n_samples,
        }
    }
}

/// A combo row with disjoint slots: 1 in hets, 2 in encoded_homs, null in
/// missings, 0 implicit.
#[derive(Debug, Clone)]
pub(crate) struct ComboValues {
    hets: Bitmap,
    encoded_homs: Bitmap,
    missings: Bitmap,
    n_samples: u32,
}

impl ComboValues {
    pub(crate) fn counts(&self) -> ValueCounts {
        let one = self.hets.cardinality();
        let two = self.encoded_homs.cardinality();
        let null = self.missings.cardinality();
        ValueCounts {
            zero: u64::from(self.n_samples) - one - two - null,
            one,
            two,
            null,
        }
    }

    /// The row in direct (Tier C) coding, ready for the dataset writer.
    pub(crate) fn into_genotype(self, entity_id: String) -> ETXRoaringGenotype {
        let mut genotype = ETXRoaringGenotype::new(entity_id);
        genotype.hets = self.hets;
        genotype.encoded_homs = self.encoded_homs;
        genotype.missings = self.missings;
        genotype
    }

    /// Per-sample values; `None` is null.
    #[cfg(test)]
    pub(crate) fn values(&self) -> Vec<Option<u8>> {
        (0..self.n_samples)
            .map(|sample| {
                if self.missings.contains(sample) {
                    None
                } else if self.encoded_homs.contains(sample) {
                    Some(2)
                } else if self.hets.contains(sample) {
                    Some(1)
                } else {
                    Some(0)
                }
            })
            .collect()
    }
}

/// Per-value sample counts of one combo over the whole cohort.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValueCounts {
    pub(crate) zero: u64,
    pub(crate) one: u64,
    pub(crate) two: u64,
    pub(crate) null: u64,
}

impl ValueCounts {
    /// `(n1 + n2) / (n0 + n1 + n2)`: carriers over non-null samples, so nulls
    /// are excluded from the denominator. `None` when every sample is null.
    /// Whole cohort, not per GWAS sample set.
    pub(crate) fn cohort_carrier_freq(&self) -> Option<f64> {
        let called = self.zero + self.one + self.two;
        (called > 0).then(|| (self.one + self.two) as f64 / called as f64)
    }
}
