//! A combo bound to dataset variants: what the condition walk evaluates.

use crate::call_set::CallSet;
use crate::call_table::VariantCalls;
use crate::spec::ComboValue;

/// Call sets are in dataset orientation (mirrored for swapped terms). Terms
/// index `variants`, which holds every variant the combo references, so two
/// terms on one dataset variant share an index.
#[derive(Debug)]
pub(crate) struct ResolvedCombo<'t> {
    default: Option<ComboValue>,
    conditions: Vec<ResolvedCondition>,
    variants: Vec<&'t VariantCalls>,
    n_samples: u32,
}

#[derive(Debug)]
pub(crate) struct ResolvedCondition {
    pub(crate) value: ComboValue,
    pub(crate) terms: Vec<ResolvedTerm>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedTerm {
    pub(crate) variant: usize,
    pub(crate) calls: CallSet,
}

impl<'t> ResolvedCombo<'t> {
    pub(crate) fn new(
        default: Option<ComboValue>,
        conditions: Vec<ResolvedCondition>,
        variants: Vec<&'t VariantCalls>,
        n_samples: u32,
    ) -> Self {
        Self {
            default,
            conditions,
            variants,
            n_samples,
        }
    }

    pub(crate) fn default_value(&self) -> Option<ComboValue> {
        self.default
    }

    pub(crate) fn conditions(&self) -> &[ResolvedCondition] {
        &self.conditions
    }

    pub(crate) fn variants(&self) -> &[&'t VariantCalls] {
        &self.variants
    }

    pub(crate) fn n_samples(&self) -> u32 {
        self.n_samples
    }
}
