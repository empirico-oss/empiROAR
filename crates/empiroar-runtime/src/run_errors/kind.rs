//! Disposition + `ErrorKind` trait.

use serde::{Deserialize, Serialize};

/// Outcome a kind expresses about its scope.
///
/// The disposition is a const property of every kind. It governs which
/// top-level array of [`ErrorSummary`] the record drains into and
/// therefore how downstream consumers interpret the record.
///
/// [`ErrorSummary`]: crate::run_errors::ErrorSummary
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Disposition {
    /// A result row WAS emitted, with caveat. The row carries the
    /// kind in its `error_kind` column. Per-row counts are the natural
    /// aggregate (sum `n_rows`).
    Exception,
    /// No result row was emitted. The metadata record is the only
    /// signal. Per-scope counts are the natural aggregate.
    Failure,
    /// Informational record that is neither a failure to alert on nor a
    /// caveat on an estimate. Per-scope counts, kept out of both the
    /// failure and the exception aggregates.
    ///
    /// Two shapes qualify:
    ///
    /// - a **scope-level** condition where rows exist but the record is not
    ///   on them (cohort trimming, partial convergence);
    /// - a **row-level** deliberate absence, where a row *is* emitted
    ///   carrying the record but holds no estimate — the work unit was
    ///   declined on purpose rather than attempted and failed
    ///   (e.g. pheno-assoc's `preflight_screened`).
    ///
    /// The second is why this is not `Exception`: an exception accompanies a
    /// *finite* result. It is not `Failure` either, since a row was written,
    /// and counting deliberate declines as failures would make a healthy
    /// run look catastrophic to alerting.
    Diagnostic,
}

/// Categorical taxonomy of errors for one operation.
///
/// Each operation owns its own enum implementing `ErrorKind`. The trait
/// requires `Copy + Eq + Hash` so the ledger can use the kind as part of
/// a `(scope, kind)` map key, and `Send + Sync + 'static` so the ledger
/// is safe to share across threads via `Arc<dyn ErrorRecorder<...>>`.
///
/// `serde_name` is the snake_case wire identifier; `stable_prefix` is
/// the human-readable display prefix used to construct row-level
/// `error_details` strings.
pub trait ErrorKind: Copy + Eq + std::hash::Hash + Send + Sync + std::fmt::Debug + 'static {
    fn disposition(self) -> Disposition;
    fn serde_name(self) -> &'static str;
    fn stable_prefix(self) -> &'static str;
}
