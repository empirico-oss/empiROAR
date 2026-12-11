//! One lock for every test in this binary that asserts on a `DecodeIoSnapshot` delta.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// Process counters are cumulative and shared by every test in the binary, so a
/// per-file lock still lets another file's decode land inside a delta. Every
/// test that reads a delta takes this one lock.
static DECODE_COUNTERS: Mutex<()> = Mutex::new(());

/// A failed test poisons the lock. Ignore the poison so one failure does not
/// cascade into every later test that takes it.
pub(crate) fn lock() -> MutexGuard<'static, ()> {
    DECODE_COUNTERS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}
