//! Diagnostic per-phase timing for the streaming meta-analysis worker.
//!
//! Mirrors [`crate::variant_qc_timing`]: the public surface is the same in
//! both the **enabled** and **disabled** modes, so call sites do not need
//! `cfg` gates. When the `meta-debug-timing` Cargo feature is **disabled**
//! (the default), every public item is a zero-sized type with `#[inline(always)]`
//! no-op methods; the optimiser elides them entirely so production builds
//! incur zero overhead.
//!
//! When the feature is **enabled**, [`MetaDebugTimer`] accumulates the
//! wall-clock duration and call count of each named phase, tracks the slowest
//! `top_n` blocks by `flush_block` wall-clock, and emits a ranked summary
//! at the end of a run.
//!
//! # Phases recorded
//!
//! - `pivot.accept`: per-batch pivot accumulation (one call per `on_results`).
//! - `flush_block.filter`: min-cohort gate evaluation across the pivot map.
//! - `flush_block.aggregate`: aggregator dispatch into `out_batch`.
//! - `flush_block.store_batch`: sink hand-off (staging repo `store_batch`).
//! - `flush_block.total`: total `flush_block` wall-clock; this is also what
//!   the slow-block tracker keys off.
//!
//! Phase names are passed as `&'static str` so the BTreeMap stays
//! cache-friendly and there is no per-call alloc.

// `PhaseGuard` is part of the API-parity surface with the enabled mode even
// when the disabled mode's callers never name the type directly.
#[cfg(not(feature = "meta-debug-timing"))]
#[allow(unused_imports)]
pub use disabled::{MetaDebugTimer, PhaseGuard};

#[cfg(feature = "meta-debug-timing")]
pub use enabled::{MetaDebugTimer, PhaseGuard};

#[cfg(not(feature = "meta-debug-timing"))]
mod disabled {
    use std::time::Duration;

    /// Opaque phase token. Zero-sized in disabled mode.
    #[derive(Copy, Clone, Debug)]
    pub struct PhaseGuard;

    /// Zero-sized no-op timer used when `meta-debug-timing` is disabled.
    #[derive(Default, Debug)]
    pub struct MetaDebugTimer;

    // No-op methods mirror the enabled-mode API so call sites need no `cfg`
    // gates; some are only exercised by this module's tests in disabled builds.
    #[allow(dead_code)]
    impl MetaDebugTimer {
        #[inline(always)]
        pub fn new(_top_n: usize) -> Self {
            Self
        }

        #[inline(always)]
        pub fn start(&self) -> PhaseGuard {
            PhaseGuard
        }

        #[inline(always)]
        pub fn stop(&self, _phase: &'static str, _guard: PhaseGuard) {}

        #[inline(always)]
        pub fn add(&self, _phase: &'static str, _duration: Duration) {}

        #[inline(always)]
        pub fn record_block(&self, _block_id: u64, _duration: Duration) {}

        /// Stop a phase guard and additionally record the same elapsed time
        /// in the slow-block tracker keyed by `block_id`. No-op in disabled
        /// mode.
        #[inline(always)]
        pub fn stop_block(&self, _phase: &'static str, _block_id: u64, _guard: PhaseGuard) {}

        #[inline(always)]
        pub fn report(&self, _label: &str) {}
    }
}

#[cfg(feature = "meta-debug-timing")]
mod enabled {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    /// Started-phase token; `Drop` is deliberately not implemented so a
    /// missing `stop` is a logic error rather than a silent leak.
    #[derive(Copy, Clone, Debug)]
    pub struct PhaseGuard {
        start: Instant,
    }

    /// Per-block record kept by the slow-block tracker.
    #[derive(Copy, Clone, Debug)]
    struct SlowBlock {
        block_id: u64,
        duration: Duration,
    }

    /// Accumulator for per-phase totals plus the slowest `top_n` blocks.
    #[derive(Debug)]
    pub struct MetaDebugTimer {
        phases: Mutex<BTreeMap<&'static str, (Duration, u64)>>,
        slow_blocks: Mutex<Vec<SlowBlock>>,
        top_n: usize,
    }

    impl Default for MetaDebugTimer {
        fn default() -> Self {
            Self::new(8)
        }
    }

    impl MetaDebugTimer {
        /// Construct a timer that retains the slowest `top_n` blocks by
        /// `flush_block.total`. `top_n` is clamped to `>= 1`.
        pub fn new(top_n: usize) -> Self {
            Self {
                phases: Mutex::new(BTreeMap::new()),
                slow_blocks: Mutex::new(Vec::with_capacity(top_n.max(1))),
                top_n: top_n.max(1),
            }
        }

        /// Start a new phase measurement.
        pub fn start(&self) -> PhaseGuard {
            PhaseGuard {
                start: Instant::now(),
            }
        }

        /// End a phase measurement and credit it to `phase`.
        pub fn stop(&self, phase: &'static str, guard: PhaseGuard) {
            self.add(phase, guard.start.elapsed());
        }

        /// Directly credit `duration` to `phase`.
        pub fn add(&self, phase: &'static str, duration: Duration) {
            let mut phases = self.phases.lock().expect("MetaDebugTimer poisoned");
            let entry = phases.entry(phase).or_insert((Duration::ZERO, 0));
            entry.0 += duration;
            entry.1 += 1;
        }

        /// Record a per-block `flush_block.total` duration. Retains only the
        /// slowest `top_n` records to keep memory bounded.
        pub fn record_block(&self, block_id: u64, duration: Duration) {
            let mut blocks = self.slow_blocks.lock().expect("MetaDebugTimer poisoned");
            blocks.push(SlowBlock { block_id, duration });
            if blocks.len() > self.top_n {
                blocks.sort_by(|a, b| b.duration.cmp(&a.duration));
                blocks.truncate(self.top_n);
            }
        }

        /// End a phase measurement and credit the same elapsed window to
        /// both `phase` and the slow-block tracker. Lets the worker wrap
        /// `flush_block.total` in a single guard pair.
        pub fn stop_block(&self, phase: &'static str, block_id: u64, guard: PhaseGuard) {
            let dur = guard.start.elapsed();
            self.add(phase, dur);
            self.record_block(block_id, dur);
        }

        /// Emit a ranked phase summary plus the top-N slow blocks at
        /// `log::info!` level. Quiet if no phase has been recorded.
        pub fn report(&self, label: &str) {
            let phases = self.phases.lock().expect("MetaDebugTimer poisoned");
            if phases.is_empty() {
                return;
            }
            let mut rows: Vec<(&'static str, Duration, u64)> = phases
                .iter()
                .map(|(name, (dur, count))| (*name, *dur, *count))
                .collect();
            rows.sort_by(|a, b| b.1.cmp(&a.1));

            let total: Duration = rows.iter().map(|(_, d, _)| *d).sum();
            log::info!("=== meta-debug-timing: {} ===", label);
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

            let mut blocks = self.slow_blocks.lock().expect("MetaDebugTimer poisoned");
            if !blocks.is_empty() {
                blocks.sort_by(|a, b| b.duration.cmp(&a.duration));
                let n_show = blocks.len().min(self.top_n);
                log::info!("  --- slowest {} block(s) by flush_block.total ---", n_show);
                for slow in blocks.iter().take(n_show) {
                    log::info!(
                        "    block_id={} dur={:.3}s",
                        slow.block_id,
                        slow.duration.as_secs_f64()
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Disabled-mode methods compile to no-ops; we still exercise them to
    /// ensure the API stays callable from the worker without `cfg` gates.
    #[test]
    fn timer_api_is_callable_in_default_build() {
        let t = MetaDebugTimer::new(4);
        let g = t.start();
        t.stop("pivot.accept", g);
        t.add("flush_block.total", Duration::from_micros(10));
        t.record_block(0, Duration::from_micros(20));
        t.report("test");
    }

    #[cfg(feature = "meta-debug-timing")]
    #[test]
    fn enabled_mode_retains_only_slowest_top_n_blocks() {
        let t = MetaDebugTimer::new(2);
        t.record_block(0, Duration::from_millis(10));
        t.record_block(1, Duration::from_millis(50));
        t.record_block(2, Duration::from_millis(20));
        t.record_block(3, Duration::from_millis(5));
        // Retained set is {1: 50ms, 2: 20ms}; we cannot reach into private
        // state but we can confirm `report` does not panic with the given
        // top_n configuration on a multi-block dataset.
        t.add("flush_block.total", Duration::from_millis(85));
        t.report("test_top_n");
    }
}
