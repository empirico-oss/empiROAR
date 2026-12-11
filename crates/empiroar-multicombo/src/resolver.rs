//! Matching spec variants to dataset ids under the allele-orientation policy.

#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashMap};
use std::fmt;

use crate::call_table::{CallTable, VariantCalls};
use crate::plan::ComboPlan;
use crate::resolved::{ResolvedCombo, ResolvedCondition, ResolvedTerm};
use crate::spec::Combo;
use crate::variant_key::VariantKey;

/// Whether a spec variant written `chr:pos:REF:ALT` may match a dataset row
/// stored `chr:pos:ALT:REF`, with its calls mirrored (k -> 2 - k).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OrientationPolicy {
    #[default]
    RemapSwapped,
    /// `--no-allele-swap-remap`: a swapped row counts as absent.
    ExactOnly,
}

/// The dataset ids a read returned.
pub(crate) trait VariantIdSet {
    fn contains_id(&self, id: &str) -> bool;
}

/// The only reader of [`OrientationPolicy`]: it names the ids to read and
/// classifies what the read returned.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VariantResolver {
    policy: OrientationPolicy,
}

impl VariantResolver {
    pub(crate) fn new(policy: OrientationPolicy) -> Self {
        Self { policy }
    }

    pub(crate) fn ids_to_read(&self, variant: &VariantKey) -> Vec<String> {
        let mut ids: Vec<String> = variant.dataset_spellings().collect();
        if self.policy == OrientationPolicy::RemapSwapped {
            ids.extend(variant.swapped().dataset_spellings());
        }
        ids
    }

    /// Classify every planned variant against the ids that were read.
    pub(crate) fn resolve(&self, plan: &ComboPlan, available: &impl VariantIdSet) -> Resolution {
        let matches = plan
            .variants()
            .map(|variant| (variant.clone(), self.classify(variant, available)))
            .collect();
        Resolution { matches }
    }

    fn classify(&self, variant: &VariantKey, available: &impl VariantIdSet) -> VariantMatch {
        let exact = first_present(variant, available);
        let swapped = match self.policy {
            OrientationPolicy::RemapSwapped => first_present(&variant.swapped(), available),
            OrientationPolicy::ExactOnly => None,
        };
        match (exact, swapped) {
            (Some(id), swapped) => VariantMatch {
                term: TermMatch::Exact(id),
                swap_ambiguous: swapped.is_some(),
                palindromic_swap: false,
            },
            (None, Some(id)) => VariantMatch {
                term: TermMatch::Swapped(id),
                swap_ambiguous: false,
                palindromic_swap: variant.is_palindromic(),
            },
            (None, None) => VariantMatch {
                term: TermMatch::Absent,
                swap_ambiguous: false,
                palindromic_swap: false,
            },
        }
    }
}

fn first_present(variant: &VariantKey, available: &impl VariantIdSet) -> Option<String> {
    variant
        .dataset_spellings()
        .find(|id| available.contains_id(id))
}

/// How one spec variant matched the dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VariantMatch {
    pub(crate) term: TermMatch,
    /// Both orientations exist; the exact one was used.
    pub(crate) swap_ambiguous: bool,
    /// Matched swapped on an A/T or C/G SNV.
    pub(crate) palindromic_swap: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TermMatch {
    Exact(String),
    Swapped(String),
    /// Stored swapped at a site that holds other ids too, so not remapped.
    MultiallelicSwap {
        id: String,
        others: Vec<String>,
    },
    Absent,
}

impl TermMatch {
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::Exact(_) => "exact",
            Self::Swapped(_) => "swapped",
            Self::MultiallelicSwap { .. } => "multiallelic_swap",
            Self::Absent => "absent",
        }
    }

    pub(crate) fn dataset_id(&self) -> Option<&str> {
        match self {
            Self::Exact(id) | Self::Swapped(id) | Self::MultiallelicSwap { id, .. } => Some(id),
            Self::Absent => None,
        }
    }
}

/// A site: canonical chromosome and position.
pub(crate) type Site = (&'static str, u32);

/// Every planned variant's match, from one read.
#[derive(Debug)]
pub(crate) struct Resolution {
    matches: HashMap<VariantKey, VariantMatch>,
}

impl Resolution {
    /// Sites of the variants matched swapped, the only sites whose other
    /// dataset ids matter.
    pub(crate) fn swapped_sites(&self) -> BTreeSet<Site> {
        self.matches
            .iter()
            .filter(|(_, m)| matches!(m.term, TermMatch::Swapped(_)))
            .map(|(key, _)| (key.chrom(), key.position()))
            .collect()
    }

    /// Withdraw the remap of every swapped match whose site `ids_at` lists
    /// another dataset id for. Mirroring k -> 2 - k is right only at a
    /// biallelic site, and a split multiallelic site stores one row per ALT,
    /// so the stored REF hom count is not the spec ALT count there.
    pub(crate) fn withhold_multiallelic_swaps(&mut self, ids_at: &HashMap<Site, Vec<String>>) {
        for (key, matched) in &mut self.matches {
            let TermMatch::Swapped(id) = &matched.term else {
                continue;
            };
            let others: Vec<String> = ids_at
                .get(&(key.chrom(), key.position()))
                .into_iter()
                .flatten()
                .filter(|other| *other != id)
                .cloned()
                .collect();
            if !others.is_empty() {
                matched.term = TermMatch::MultiallelicSwap {
                    id: id.clone(),
                    others,
                };
            }
        }
    }

    /// Bind `combo` to `table`, or say why it must be skipped. Any absent
    /// variant skips the combo: dropping a term would change the pattern.
    /// So does a swapped term at a multiallelic site.
    pub(crate) fn bind<'t>(
        &self,
        combo: &Combo,
        table: &'t CallTable,
    ) -> Result<ResolvedCombo<'t>, SkipReason> {
        let mut variants = LocalVariants::new(table);
        let mut slots: HashMap<&VariantKey, (usize, bool)> = HashMap::new();
        let mut absent = Vec::new();
        let mut multiallelic = Vec::new();
        for key in combo.referenced() {
            match self.located(key, &mut variants) {
                Ok(slot) => {
                    slots.insert(key, slot);
                }
                Err(Unbound::Absent) => absent.push(key.to_string()),
                Err(Unbound::MultiallelicSwap { id, others }) => {
                    multiallelic.push(MultiallelicTerm {
                        variant: key.to_string(),
                        stored: id.to_owned(),
                        others: others.to_vec(),
                        allele: key.alt_allele().to_owned(),
                    })
                }
            }
        }
        if !absent.is_empty() {
            return Err(SkipReason::AbsentVariant { variants: absent });
        }
        if !multiallelic.is_empty() {
            return Err(SkipReason::MultiallelicSwap {
                terms: multiallelic,
            });
        }
        let conditions = combo
            .conditions()
            .iter()
            .map(|condition| ResolvedCondition {
                value: condition.value,
                terms: condition
                    .terms
                    .iter()
                    .map(|term| {
                        let (variant, swapped) = slots[&term.variant];
                        let calls = if swapped {
                            term.calls.mirrored()
                        } else {
                            term.calls
                        };
                        ResolvedTerm { variant, calls }
                    })
                    .collect(),
            })
            .collect();
        Ok(ResolvedCombo::new(
            combo.default_value(),
            conditions,
            variants.calls,
            table.n_samples(),
        ))
    }

    pub(crate) fn match_of(&self, variant: &VariantKey) -> Option<&VariantMatch> {
        self.matches.get(variant)
    }

    /// `combo`'s variants that matched in the swapped orientation.
    pub(crate) fn swaps_in(&self, combo: &Combo) -> Vec<SwappedTerm> {
        combo
            .referenced()
            .iter()
            .filter_map(|variant| {
                let matched = self.matches.get(variant)?;
                let TermMatch::Swapped(id) = &matched.term else {
                    return None;
                };
                Some(SwappedTerm {
                    variant: variant.to_string(),
                    dataset_id: id.clone(),
                    palindromic: matched.palindromic_swap,
                })
            })
            .collect()
    }

    /// Combo-local variant index and whether calls must be mirrored.
    fn located<'r>(
        &'r self,
        key: &VariantKey,
        variants: &mut LocalVariants<'_>,
    ) -> Result<(usize, bool), Unbound<'r>> {
        let (id, swapped) = match self.matches.get(key).map(|m| &m.term) {
            Some(TermMatch::Exact(id)) => (id, false),
            Some(TermMatch::Swapped(id)) => (id, true),
            Some(TermMatch::MultiallelicSwap { id, others }) => {
                return Err(Unbound::MultiallelicSwap { id, others })
            }
            Some(TermMatch::Absent) | None => return Err(Unbound::Absent),
        };
        let index = variants.index_of(id).ok_or(Unbound::Absent)?;
        Ok((index, swapped))
    }
}

/// Why a spec variant has no call bitmaps for a combo.
enum Unbound<'r> {
    Absent,
    MultiallelicSwap { id: &'r str, others: &'r [String] },
}

/// A combo variant read from a row stored with REF and ALT swapped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SwappedTerm {
    /// The spec variant, canonical spelling.
    pub(crate) variant: String,
    pub(crate) dataset_id: String,
    /// A/T or C/G: the swap cannot be told from a strand flip.
    pub(crate) palindromic: bool,
}

/// Dataset variants of one combo, indexed in first-use order.
struct LocalVariants<'t> {
    table: &'t CallTable,
    index: HashMap<&'t str, usize>,
    calls: Vec<&'t VariantCalls>,
}

impl<'t> LocalVariants<'t> {
    fn new(table: &'t CallTable) -> Self {
        Self {
            table,
            index: HashMap::new(),
            calls: Vec::new(),
        }
    }

    fn index_of(&mut self, id: &str) -> Option<usize> {
        let (id, calls) = self.table.get(id)?;
        let next = self.calls.len();
        let index = *self.index.entry(id).or_insert(next);
        if index == next {
            self.calls.push(calls);
        }
        Some(index)
    }
}

/// Why a combo produced no row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SkipReason {
    /// Spec variants (canonical spelling) the dataset does not hold.
    AbsentVariant { variants: Vec<String> },
    /// Spec variants stored only swapped, at a site with other ids.
    MultiallelicSwap { terms: Vec<MultiallelicTerm> },
}

/// A swapped term that was not remapped because its site is multiallelic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MultiallelicTerm {
    /// The spec variant, canonical spelling.
    variant: String,
    stored: String,
    /// The site's other dataset ids.
    others: Vec<String>,
    /// The spec ALT, the stored REF.
    allele: String,
}

impl SkipReason {
    /// Stable code recorded in the manifest.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::AbsentVariant { .. } => "absent_variant",
            Self::MultiallelicSwap { .. } => "multiallelic_swap",
        }
    }
}

impl fmt::Display for SkipReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AbsentVariant { variants } => {
                write!(f, "absent variant(s) {}", variants.join(", "))
            }
            Self::MultiallelicSwap { terms } => {
                let terms: Vec<String> = terms
                    .iter()
                    .map(|t| {
                        let all_zero: Vec<String> = std::iter::once(&t.stored)
                            .chain(&t.others)
                            .map(|id| format!("{id} call 0"))
                            .collect();
                        format!(
                            "{variant} is stored as {stored} beside {others}, a split \
                             multiallelic site, so its {allele} count cannot be read from one \
                             stored row: carriers of the other ALTs are in the other rows. Express \
                             the term over the site's stored rows, for example {allele} count 2 as \
                             {all_zero}, with the matching conditions for 1 and 0",
                            variant = t.variant,
                            stored = t.stored,
                            others = t.others.join(", "),
                            allele = t.allele,
                            all_zero = all_zero.join(" AND "),
                        )
                    })
                    .collect();
                write!(
                    f,
                    "REF/ALT swap at a multiallelic site, where mirrored calls would be wrong: {}",
                    terms.join("; ")
                )
            }
        }
    }
}
