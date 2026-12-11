//! Monotonic clock seam used by the meta pipeline.
//!
//! The streaming GWAS runner emits per-block events on a single thread, and
//! the meta worker times each phase by sampling [`Instant::now`]. Tests for
//! the resulting durations would be flaky against the real clock; injecting
//! this trait lets unit tests pin time and assert on exact accumulated
//! durations without sleeping.
//!
//! Production code wires [`SystemClock`]; tests wire a stubbed clock that
//! returns a controlled sequence of instants.

use std::sync::Arc;
use std::time::Instant;

/// Pluggable monotonic clock.
///
/// Returns [`Instant`] values that are non-decreasing across calls within a
/// single implementation. Implementors are expected to be cheap to call (a
/// single syscall or atomic load) so the recv-loop instrumentation does not
/// distort the very thing it measures.
pub trait Clock: Send + Sync {
    fn now(&self) -> Instant;
}

/// The default production clock; thin wrapper over [`Instant::now`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    #[inline]
    fn now(&self) -> Instant {
        Instant::now()
    }
}

/// Convenience: a default `Arc<dyn Clock>` for production wiring.
pub fn system_clock() -> Arc<dyn Clock> {
    Arc::new(SystemClock)
}

#[cfg(test)]
pub(crate) mod test_support {
    //! Deterministic clock for unit tests.
    //!
    //! Returns successive [`Instant`]s spaced by configurable durations. Each
    //! call to [`StubClock::now`] consumes one delta from the queue (or yields
    //! the same instant if the queue is empty), so tests can pin both the
    //! number of clock samples and the durations between them.

    use super::*;
    use std::sync::Mutex;
    use std::time::Duration;

    pub struct StubClock {
        anchor: Instant,
        offset: Mutex<Duration>,
        deltas: Mutex<std::collections::VecDeque<Duration>>,
    }

    impl StubClock {
        pub fn new(deltas: impl IntoIterator<Item = Duration>) -> Self {
            Self {
                anchor: Instant::now(),
                offset: Mutex::new(Duration::ZERO),
                deltas: Mutex::new(deltas.into_iter().collect()),
            }
        }
    }

    impl Clock for StubClock {
        fn now(&self) -> Instant {
            let mut deltas = self.deltas.lock().unwrap();
            let mut offset = self.offset.lock().unwrap();
            let step = deltas.pop_front().unwrap_or(Duration::ZERO);
            *offset += step;
            self.anchor + *offset
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn system_clock_is_monotonic_across_two_calls() {
        let c = SystemClock;
        let a = c.now();
        let b = c.now();
        assert!(b >= a);
    }

    #[test]
    fn stub_clock_advances_by_supplied_deltas() {
        use test_support::StubClock;
        let clock = StubClock::new(vec![
            Duration::from_millis(5),
            Duration::from_millis(7),
            Duration::from_millis(11),
        ]);
        let t0 = clock.now();
        let t1 = clock.now();
        let t2 = clock.now();
        assert_eq!(t1 - t0, Duration::from_millis(7));
        assert_eq!(t2 - t1, Duration::from_millis(11));
    }
}
