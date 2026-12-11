//! A per-key memo where one caller builds a missing value while peers wait
//! for it, so concurrent resolutions of one key read storage once.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Condvar, Mutex};

use super::lock;

pub(super) struct SingleFlight<K, V> {
    flights: Mutex<HashMap<K, Arc<Flight<V>>>>,
}

struct Flight<V> {
    state: Mutex<State<V>>,
    settled: Condvar,
}

enum State<V> {
    /// Nothing built, or the last build failed: the next caller builds, so
    /// an error is never cached.
    Vacant,
    Building,
    Ready(Arc<V>),
}

impl<K: Eq + Hash + Clone, V> SingleFlight<K, V> {
    pub(super) fn new() -> Self {
        Self {
            flights: Mutex::new(HashMap::new()),
        }
    }

    /// The value for `key`, built by `build` when no caller has built it.
    ///
    /// No lock is held while `build` runs. A caller that finds a build in
    /// flight waits for it, unless it is a rayon worker: the builder may be
    /// waiting on rayon jobs, including one beneath this worker on its own
    /// stack, so a worker never blocks on it and builds its own copy
    /// instead (the in-flight build still settles the memo).
    pub(super) fn get_or_try_build<E>(
        &self,
        key: &K,
        build: impl FnOnce() -> Result<V, E>,
    ) -> Result<Arc<V>, E> {
        let flight = Arc::clone(lock(&self.flights).entry(key.clone()).or_insert_with(|| {
            Arc::new(Flight {
                state: Mutex::new(State::Vacant),
                settled: Condvar::new(),
            })
        }));
        let mut state = lock(&flight.state);
        loop {
            match &*state {
                State::Ready(value) => return Ok(Arc::clone(value)),
                State::Vacant => break,
                State::Building if rayon::current_thread_index().is_some() => {
                    drop(state);
                    return build().map(Arc::new);
                }
                State::Building => {
                    state = flight
                        .settled
                        .wait(state)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            }
        }
        *state = State::Building;
        drop(state);
        let mut settle = Settle {
            flight: &flight,
            ready: None,
        };
        let value = Arc::new(build()?);
        settle.ready = Some(Arc::clone(&value));
        Ok(value)
    }
}

/// Publishes a build's outcome when it ends, including by error or panic,
/// so waiters never hang on an abandoned build.
struct Settle<'a, V> {
    flight: &'a Flight<V>,
    ready: Option<Arc<V>>,
}

impl<V> Drop for Settle<'_, V> {
    fn drop(&mut self) {
        *lock(&self.flight.state) = match self.ready.take() {
            Some(value) => State::Ready(value),
            None => State::Vacant,
        };
        self.flight.settled.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;
    use std::time::Duration;

    use super::*;

    #[test]
    fn peers_wait_for_one_build() {
        let memo = SingleFlight::<&str, usize>::new();
        let builds = AtomicUsize::new(0);
        let barrier = Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    barrier.wait();
                    let value = memo
                        .get_or_try_build(&"k", || {
                            builds.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(Duration::from_millis(50));
                            Ok::<_, ()>(7)
                        })
                        .unwrap();
                    assert_eq!(*value, 7);
                });
            }
        });
        assert_eq!(builds.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_failed_or_panicked_build_is_retried() {
        let memo = SingleFlight::<&str, usize>::new();
        assert_eq!(memo.get_or_try_build(&"k", || Err("down")), Err("down"));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = memo.get_or_try_build(&"k", || -> Result<usize, ()> { panic!("boom") });
        }));
        assert!(panicked.is_err());
        assert_eq!(*memo.get_or_try_build(&"k", || Ok::<_, ()>(3)).unwrap(), 3);
        assert_eq!(
            *memo
                .get_or_try_build(&"k", || -> Result<usize, ()> { unreachable!() })
                .unwrap(),
            3
        );
    }

    #[test]
    fn a_waiting_peer_rebuilds_after_the_builder_fails() {
        let memo = SingleFlight::<&str, usize>::new();
        let started = Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let result = memo.get_or_try_build(&"k", || {
                    started.wait();
                    std::thread::sleep(Duration::from_millis(50));
                    Err("down")
                });
                assert_eq!(result, Err("down"));
            });
            started.wait();
            assert_eq!(
                *memo.get_or_try_build(&"k", || Ok::<_, &str>(9)).unwrap(),
                9
            );
        });
    }
}
