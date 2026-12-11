//! One entry in an [`ErrorSummary`] array.
//!
//! [`ErrorSummary`]: crate::run_errors::ErrorSummary

use serde::{Deserialize, Serialize};

use super::kind::ErrorKind;
use super::payload::Payload;
use super::work_unit::WorkUnit;

/// One entry in an [`ErrorSummary`] array.
///
/// Field semantics depend on the kind's [`Disposition`]:
///
/// | Disposition  | `n_rows`               | `payload`              |
/// |--------------|------------------------|------------------------|
/// | Exception    | rows that hit the kind | rarely populated       |
/// | Failure      | unused (skipped)       | rarely populated       |
/// | Diagnostic   | unused (skipped)       | structured context     |
///
/// Per-disposition skipping happens in the JSON serializer so the wire
/// shape stays minimal; the in-memory shape is unified for ergonomics
/// (one `Vec` type per array, one builder method shape).
///
/// [`Disposition`]: super::kind::Disposition
/// [`ErrorSummary`]: crate::run_errors::ErrorSummary
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(
    serialize = "W: Serialize, K: Serialize, P: Serialize",
    deserialize = "W: serde::de::DeserializeOwned, K: serde::de::DeserializeOwned, \
                   P: serde::de::DeserializeOwned"
))]
pub struct ErrorRecord<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind + Serialize + serde::de::DeserializeOwned,
    P: Payload,
{
    /// Identity tuple this record describes.
    pub work_unit: W,
    /// Categorical kind. Disposition is a const property of the kind.
    pub kind: K,
    /// Number of result rows that hit this kind in this work unit.
    /// Always 0 for Failure/Diagnostic kinds. Skipped from JSON when 0
    /// so non-Exception records do not carry a misleading zero.
    #[serde(default, skip_serializing_if = "u64_is_zero")]
    pub n_rows: u64,
    /// Optional human-readable example of this kind's `error_details`,
    /// captured from the first writer (set-once).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example_detail: Option<String>,
    /// Operation-specific structured payload. Use `()` for ops that do
    /// not need one. The payload type is an enum tagged on the wire by
    /// `payload_kind`; the variant `Flat` (or whatever the operation
    /// designates as its `Default`) is skipped from JSON via the
    /// `is_default_payload` helper, so flat records emit no `payload`
    /// field.
    #[serde(default, skip_serializing_if = "is_default_payload")]
    pub payload: P,
}

#[inline]
fn u64_is_zero(value: &u64) -> bool {
    *value == 0
}

#[inline]
fn is_default_payload<P: Default + PartialEq>(value: &P) -> bool {
    *value == P::default()
}
