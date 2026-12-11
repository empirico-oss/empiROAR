//! Marker trait for the operation-specific payload carried on
//! [`super::ErrorRecord`].
//!
//! The bound shape mirrors [`super::WorkUnit`]: a single marker trait
//! with a blanket impl, so callers parameterising
//! [`super::ErrorSummary`] / [`super::ErrorLedger`] /
//! [`super::SummaryBuilder`] only have to write `P: Payload` instead of
//! repeating the same seven-bound `where` clause across every
//! signature.

use serde::{de::DeserializeOwned, Serialize};

/// Operation-specific structured payload attached to an
/// [`super::ErrorRecord`]. Use the unit type or a `Default`-able enum
/// for ops that do not need a payload.
///
/// Bounds:
/// - `Clone + Send + Sync + 'static`: payload values move freely across
///   the ledger and summary builders.
/// - `Default + PartialEq`: required by the JSON serializer to skip
///   default-valued payloads from the wire shape so flat records emit
///   no `payload` field.
/// - `Serialize + DeserializeOwned`: JSON metadata round-trip.
pub trait Payload:
    Clone + Default + PartialEq + Send + Sync + Serialize + DeserializeOwned + 'static
{
}

impl<T> Payload for T where
    T: Clone + Default + PartialEq + Send + Sync + Serialize + DeserializeOwned + 'static
{
}
