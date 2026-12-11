//! Process-global cooperative cancellation.
//!
//! Long-running native runs invoked through the Python bindings release the GIL
//! (`py.detach`) but historically never observed a `KeyboardInterrupt`, so a
//! notebook interrupt was a no-op until the whole native call returned. This
//! module provides a single process-global flag that runner loops poll at coarse
//! work-unit boundaries. The PyO3 control plane resets it before a run and
//! requests cancellation when a Python signal is pending. The `empiroar` binary
//! may also request cancellation from its SIGTERM handler. Native domain code
//! observes the flag but must not reset it.
//!
//! A process-global flag is correct only while PyO3 enforces one active native
//! analysis per interpreter process. Without that single-run guard, one run
//! could reset or observe another run's cancellation. Supporting concurrent
//! analyses requires per-run tokens instead.
//!
//! Check immediately before each file, block, chromosome, phenotype, pass, or
//! queued Rayon task, and immediately after a blocking I/O or numerical call.
//! Do not poll per variant or pair unless measurements show that a work unit is
//! too coarse. Cancellation is cooperative: an active BLAS/LAPACK, Parquet,
//! Polars, or object-store call is not preempted and may finish before the next
//! checkpoint observes the request.
//!
//! Observation must propagate as [`Cancelled`], a dedicated domain cancellation
//! variant, or [`std::io::ErrorKind::Interrupted`] for I/O-shaped APIs. It must
//! not become an empty/default success or pass through malformed-input tolerance.
//! On unwind, close only the currently open writer as needed for structural
//! validity, stop launching work, abort staged publication, join workers, and do
//! not emit success metadata. The PyO3 layer applies exception precedence: the
//! first captured Python signal exception unchanged, then a set native flag,
//! then a worker cancellation marker, then an ordinary worker error, then
//! success.

use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

static CANCELLED: AtomicBool = AtomicBool::new(false);

/// Returns `true` if cancellation has been requested for the current run.
///
/// Uses `Ordering::Relaxed`: this is a cooperative liveness signal, not a
/// synchronization point, so a plain memory read is all that is required.
#[inline]
pub fn is_cancelled() -> bool {
    CANCELLED.load(Ordering::Relaxed)
}

/// Requests cancellation of the current run. Idempotent.
pub fn request_cancel() {
    CANCELLED.store(true, Ordering::Relaxed);
}

/// Clears the cancellation flag at the start of a uniquely owned run.
///
/// Only the Python control plane may reset the process-global flag, while
/// holding its single-run guard, so a prior notebook or REPL cancellation cannot
/// leak into the next call or erase cancellation for an overlapping call. The
/// CLI SIGTERM handler requests cancellation and must not call this.
pub fn reset_cancel() {
    CANCELLED.store(false, Ordering::Relaxed);
}

/// Serializes tests that mutate the process-global cancel flag.
///
/// `cargo test -p empiroar --lib` runs every lib test in one process. A
/// dispatch test that calls [`request_cancel`] and an engine test that polls
/// [`is_cancelled`] otherwise race, and the engine returns [`Cancelled`].
/// Production code must not take this lock or reset the flag.
#[doc(hidden)]
pub fn cancel_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|err| err.into_inner())
}

/// Marker error returned by runner loops when a cancellation is observed.
///
/// It is `'static + Send + Sync` so it slots into the `Box<dyn Error>` used by
/// the GWAS/convert/LD-prune/clump runners. The PyO3 layer recognizes it and
/// surfaces a Python `KeyboardInterrupt` instead of a generic error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

/// Stable message used to recognize a cancellation after it has been stringified
/// across an error boundary (some runners collapse errors to `String`).
pub const CANCELLED_MESSAGE: &str = "run cancelled by interrupt";

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(CANCELLED_MESSAGE)
    }
}

impl Error for Cancelled {}

/// Returns the canonical cancellation marker when cancellation was requested.
#[inline]
pub fn check_cancelled() -> Result<(), Cancelled> {
    if is_cancelled() {
        Err(Cancelled)
    } else {
        Ok(())
    }
}

/// Builds an `io::Error` (`ErrorKind::Interrupted`) carrying [`Cancelled`], for
/// the runners whose control-flow error type is `std::io::Error` (LD report).
pub fn cancelled_io() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Interrupted, Cancelled)
}

/// Returns an interrupted I/O error when cancellation was requested.
#[inline]
pub fn check_cancelled_io() -> std::io::Result<()> {
    check_cancelled().map_err(|_| cancelled_io())
}

/// Returns `true` if `message` denotes a cancellation, whether the underlying
/// error is a [`Cancelled`] value or a string that has already crossed an error
/// boundary.
pub fn is_cancelled_message(message: &str) -> bool {
    message.contains(CANCELLED_MESSAGE)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The flag is process-global; serialize the tests that mutate it so the
    // default multi-threaded harness cannot interleave their assertions.
    // Same lock as dependents: this crate's own tests run in a separate
    // harness, but sharing the lock keeps one mutation protocol.

    #[test]
    fn set_reset_observe_semantics() {
        let _guard = cancel_test_lock();
        reset_cancel();
        assert!(!is_cancelled());

        request_cancel();
        assert!(is_cancelled());

        // Idempotent.
        request_cancel();
        assert!(is_cancelled());

        reset_cancel();
        assert!(!is_cancelled());
    }

    #[test]
    fn cancelled_marker_display_and_recognition() {
        // Pure value semantics; no global-flag mutation, but take the lock to
        // avoid observing a transient flag set by a sibling test.
        let _guard = cancel_test_lock();
        let c = Cancelled;
        assert_eq!(c.to_string(), CANCELLED_MESSAGE);
        assert!(is_cancelled_message(&c.to_string()));
        assert!(is_cancelled_message(&format!("wrapped: {c}")));
        assert!(!is_cancelled_message("some other failure"));

        let io = cancelled_io();
        assert_eq!(io.kind(), std::io::ErrorKind::Interrupted);
        assert!(is_cancelled_message(&io.to_string()));
    }

    #[test]
    fn check_helpers_return_canonical_cancellation_errors() {
        let _guard = cancel_test_lock();
        reset_cancel();
        assert_eq!(check_cancelled(), Ok(()));
        assert!(check_cancelled_io().is_ok());

        request_cancel();
        assert_eq!(check_cancelled(), Err(Cancelled));
        assert_eq!(
            check_cancelled_io()
                .expect_err("cancelled I/O checkpoint")
                .kind(),
            std::io::ErrorKind::Interrupted
        );
        reset_cancel();
    }
}
