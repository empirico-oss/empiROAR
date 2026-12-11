//! Multicombo: a synthetic genomic entity defined by an ordered
//! list of conditions over (variant, ALT-allele call set) terms, where the
//! first match gives the sample's value and `default_value` covers the rest.
//!
//! Experimental. [`run_multicombo`] is the only entry point: it reads the
//! combos and the dataset, writes the composite dataset, the manifest at
//! `{output}/_empiroar/multicombo_manifest.parquet` and the run sidecar, and
//! logs one WARN per skipped or remapped combo plus a summary line.
//!
//! Inside, an I/O-free core does the work:
//!
//! 1. `ComboSpec` parses and validates the JSONL definitions, refusing bad
//!    input with its line number and dropping shadowed conditions.
//! 2. `ComboPlan` deduplicates the referenced variants and asks the
//!    `VariantResolver` which dataset ids to read.
//! 3. The run layer folds those ids into a `CallTable`.
//! 4. `VariantResolver::resolve` classifies each variant as exact, swapped
//!    or absent; `Resolution::bind` turns a combo into a `ResolvedCombo` or a
//!    `SkipReason`.
//! 5. `ConditionWalk` evaluates a resolved combo with bitmap algebra into
//!    `ComboValues`, a row with disjoint slots.
//! 6. `ComboManifest` records every combo's resolution, status and counts.

mod call_set;
mod call_table;
mod manifest;
mod plan;
mod resolved;
mod resolver;
mod run;
mod spec;
#[cfg(test)]
mod test_cohort;
mod variant_key;
mod walk;

pub use resolver::OrientationPolicy;
pub use run::{
    parameter_report, refuse_output_in_input, run_multicombo, MulticomboError, MulticomboRequest,
    RunTally, MULTICOMBO_RUN,
};
pub use walk::MissingPolicy;

/// Arrow schema of `{output}/_empiroar/multicombo_manifest.parquet`.
pub fn manifest_schema() -> arrow::datatypes::SchemaRef {
    ComboManifest::schema()
}

pub(crate) use call_table::CallTable;
pub(crate) use manifest::{ComboManifest, ComboStatus, ManifestRun};
pub(crate) use plan::ComboPlan;
pub(crate) use resolver::{Resolution, SkipReason, VariantResolver};
pub(crate) use spec::{Combo, ComboSpec};
pub(crate) use walk::{ComboValues, ConditionWalk, ValueCounts};
