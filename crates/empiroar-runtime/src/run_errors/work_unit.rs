//! Marker trait for the identity tuple a record is keyed on.

use serde::{de::DeserializeOwned, Serialize};

/// The smallest planned unit one operation schedules and at which a
/// failure / exception / diagnostic record is meaningful.
///
/// GWAS uses `GwasWorkUnit { sample_set_id, phenotype_id, chromosome }`
/// (one for every triplet in the planned cross product); WGR uses
/// `WgrWorkUnit { sample_set_id, phenotype_id }` (the L1 fit is shared
/// across chromosomes, so a single failure invalidates every chromosome
/// partition for that phenotype). New operations define their own struct
/// and impl this marker trait.
///
/// "Work unit" matches what the ledger already does at runtime:
/// `register_planned(work_units)`, `mark_emitted_batch(work_units)`, and
/// the `work_units_*` counters in [`super::ErrorTotals`]. The trait
/// avoids the GWAS-leaky `Analysis` framing and the partition-shape
/// claim that `Partition` would make (WGR's work unit is coarser than
/// its on-disk partition).
///
/// Marker bounds are exactly what the ledger and the summary types
/// require: `Clone + Eq + Hash` for map keys, `Send + Sync + 'static`
/// for cross-thread sharing, `Serialize + DeserializeOwned` for JSON
/// metadata round-trip.
pub trait WorkUnit:
    Clone
    + Eq
    + std::hash::Hash
    + Send
    + Sync
    + std::fmt::Debug
    + Serialize
    + DeserializeOwned
    + 'static
{
}

impl<T> WorkUnit for T where
    T: Clone
        + Eq
        + std::hash::Hash
        + Send
        + Sync
        + std::fmt::Debug
        + Serialize
        + DeserializeOwned
        + 'static
{
}
