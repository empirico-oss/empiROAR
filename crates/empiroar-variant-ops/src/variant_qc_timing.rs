//! Diagnostic per-phase timing for `empiroar variant-qc`.
//!
//! When the `qc-debug-timing` Cargo feature is **disabled** (the default),
//! every public item in this module is a zero-sized type whose methods are
//! `#[inline(always)]` no-ops. The optimiser (and `cargo check`) elides all
//! call sites entirely, so production / release builds incur no runtime cost
//! and no extra symbols.
//!
//! When the feature is **enabled**, `PhaseTimer` accumulates the wall-clock
//! duration and call count of each named phase, and `report` emits a sorted
//! summary via `log::info!` at the end of a run.
//!
//! # Usage at call sites
//!
//! ```ignore
//! let timer = PhaseTimer::new();
//! let g = timer.start();
//! do_work();
//! timer.stop("io.next_batch", g);
//! // ... more phases ...
//! timer.report("variant_qc.run_qc_analysis");
//! ```
//!
//! Because both the enabled and disabled implementations expose the same
//! method signatures (modulo the opaque `PhaseGuard` token), call sites do
//! not need any `cfg` gates.

#[cfg(not(feature = "qc-debug-timing"))]
pub use disabled::{PhaseGuard, PhaseTimer};

#[cfg(feature = "qc-debug-timing")]
pub use enabled::{PhaseGuard, PhaseTimer};

#[cfg(not(feature = "qc-debug-timing"))]
mod disabled {
    /// Opaque token returned by `PhaseTimer::start` and consumed by `stop`.
    /// Zero-sized in disabled mode; the compiler removes it.
    #[derive(Copy, Clone, Debug)]
    pub struct PhaseGuard;

    /// No-op timer used when `qc-debug-timing` is disabled.
    #[derive(Default, Debug)]
    pub struct PhaseTimer;

    impl PhaseTimer {
        #[inline(always)]
        pub fn new() -> Self {
            Self
        }

        #[inline(always)]
        pub fn start(&self) -> PhaseGuard {
            PhaseGuard
        }

        #[inline(always)]
        pub fn stop(&self, _phase: &'static str, _guard: PhaseGuard) {}

        #[inline(always)]
        pub fn add(&self, _phase: &'static str, _duration: std::time::Duration) {}

        #[inline(always)]
        pub fn report(&self, _label: &str) {}
    }

    #[cfg(test)]
    mod tests {
        use super::PhaseTimer;

        #[test]
        fn disabled_timer_methods_are_noops() {
            // In the default (disabled) build these are zero-cost no-ops; the
            // test exists only to register the symbols for coverage and confirm
            // the start/stop/add/report surface compiles and runs without panic.
            let timer = PhaseTimer::new();
            let guard = timer.start();
            timer.stop("phase", guard);
            timer.add("phase", std::time::Duration::from_millis(1));
            timer.report("label");
        }
    }
}

#[cfg(feature = "qc-debug-timing")]
mod enabled {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    /// Started-phase token; `Drop` is intentionally not implemented so that
    /// forgetting to call `stop` is a logic error rather than silent leakage.
    #[derive(Copy, Clone, Debug)]
    pub struct PhaseGuard {
        start: Instant,
    }

    /// Per-phase accumulator: total wall-clock duration and call count.
    #[derive(Debug)]
    pub struct PhaseTimer {
        phases: Mutex<BTreeMap<&'static str, (Duration, u64)>>,
    }

    impl Default for PhaseTimer {
        fn default() -> Self {
            Self::new()
        }
    }

    impl PhaseTimer {
        pub fn new() -> Self {
            Self {
                phases: Mutex::new(BTreeMap::new()),
            }
        }

        /// Start a new phase measurement.
        pub fn start(&self) -> PhaseGuard {
            PhaseGuard {
                start: Instant::now(),
            }
        }

        /// End a phase measurement started by `start` and credit it to `phase`.
        pub fn stop(&self, phase: &'static str, guard: PhaseGuard) {
            self.add(phase, guard.start.elapsed());
        }

        /// Directly credit `duration` to `phase`. Useful when the elapsed time
        /// is already known (e.g. computed from external clocks).
        pub fn add(&self, phase: &'static str, duration: Duration) {
            let mut phases = self.phases.lock().expect("PhaseTimer mutex poisoned");
            let entry = phases.entry(phase).or_insert((Duration::ZERO, 0));
            entry.0 += duration;
            entry.1 += 1;
        }

        /// Emit a sorted (by total duration descending) phase summary at
        /// `log::info!` level.
        pub fn report(&self, label: &str) {
            let phases = self.phases.lock().expect("PhaseTimer mutex poisoned");
            if phases.is_empty() {
                return;
            }
            let mut rows: Vec<(&'static str, Duration, u64)> = phases
                .iter()
                .map(|(name, (dur, count))| (*name, *dur, *count))
                .collect();
            rows.sort_by(|a, b| b.1.cmp(&a.1));

            let total: Duration = rows.iter().map(|(_, d, _)| *d).sum();
            log::info!("=== qc-debug-timing: {} ===", label);
            log::info!(
                "  {:<32} {:>10}  {:>6}  {:>8}  {:>12}",
                "phase",
                "total_s",
                "share",
                "n_calls",
                "avg_us"
            );
            for (name, dur, n) in &rows {
                let pct = if total.as_nanos() > 0 {
                    100.0 * dur.as_nanos() as f64 / total.as_nanos() as f64
                } else {
                    0.0
                };
                let avg_us = if *n > 0 {
                    dur.as_micros() as f64 / *n as f64
                } else {
                    0.0
                };
                log::info!(
                    "  {:<32} {:>10.3}  {:>5.1}%  {:>8}  {:>12.1}",
                    name,
                    dur.as_secs_f64(),
                    pct,
                    n,
                    avg_us
                );
            }
            log::info!(
                "  {:<32} {:>10.3}  {:>6}",
                "SUM(measured phases)",
                total.as_secs_f64(),
                "100.0%"
            );
        }
    }
}
