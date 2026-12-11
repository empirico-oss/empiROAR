//! Throttled, lock-free-on-contention progress and ETA reporter for multi-threaded scans.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Default minimum wall-clock interval between progress log lines.
pub const DEFAULT_PROGRESS_INTERVAL_SECS: u64 = 10;

/// Mutable throttle state, guarded by a mutex so parallel callers share one
/// logging cadence.
struct ProgressThrottle {
    last_log: Instant,
    /// Whole-percent value at the last emitted line; the next line requires a
    /// strictly higher percent, so identical percents never re-log.
    last_pct: u8,
}

/// Shared progress tracker with linear ETA extrapolation and `try_lock` throttling.
///
/// [`add`](Self::add) is safe to call from many threads: `done` is an atomic
/// and the log cadence is coordinated through a mutex that is only ever
/// `try_lock`ed, so a contended tick is skipped rather than blocking the hot
/// path. When `enabled` is false the reporter still tallies work but never
/// logs. Lines read `"{label} progress: {pct}% ({done}/{total} {unit}) ..."`.
pub struct ProgressReporter {
    label: String,
    unit: String,
    total: u64,
    done: AtomicU64,
    start: Instant,
    enabled: bool,
    interval: Duration,
    throttle: Mutex<ProgressThrottle>,
}

impl ProgressReporter {
    /// Build a reporter for `total` work units of `unit` under `label`.
    /// `interval_secs == 0` falls back to [`DEFAULT_PROGRESS_INTERVAL_SECS`].
    pub fn new(
        label: impl Into<String>,
        unit: impl Into<String>,
        total: u64,
        enabled: bool,
        interval_secs: u64,
    ) -> Self {
        let interval = Duration::from_secs(if interval_secs == 0 {
            DEFAULT_PROGRESS_INTERVAL_SECS
        } else {
            interval_secs
        });
        let start = Instant::now();
        Self {
            label: label.into(),
            unit: unit.into(),
            total,
            done: AtomicU64::new(0),
            start,
            enabled,
            interval,
            throttle: Mutex::new(ProgressThrottle {
                last_log: start,
                last_pct: 0,
            }),
        }
    }

    /// Enabled reporter with a zero throttle interval so only whole-percent
    /// advancement gates logging.
    #[cfg(test)]
    fn with_zero_interval(label: &str, unit: &str, total: u64) -> Self {
        Self {
            interval: Duration::from_secs(0),
            ..Self::new(label, unit, total, true, 1)
        }
    }

    /// Total work units the run is measured against (0 disables percent/ETA).
    pub fn total(&self) -> u64 {
        self.total
    }

    /// Work units credited so far across all callers.
    pub fn done(&self) -> u64 {
        self.done.load(Ordering::Relaxed)
    }

    /// Percent complete for `done` units, clamped to 100; 0 when the total is unknown.
    pub fn percent(&self, done: u64) -> u8 {
        if self.total == 0 {
            return 0;
        }
        ((done.saturating_mul(100) / self.total).min(100)) as u8
    }

    /// Linear time-remaining estimate after `done` units in `elapsed`. `None`
    /// before any work is credited, when the total is unknown, or at completion.
    pub fn eta(&self, done: u64, elapsed: Duration) -> Option<Duration> {
        if done == 0 || self.total == 0 || done >= self.total {
            return None;
        }
        let remaining = self.total - done;
        // f64 avoids Duration overflow on elapsed * remaining.
        let secs = elapsed.as_secs_f64() * (remaining as f64) / (done as f64);
        Some(Duration::from_secs_f64(secs))
    }

    /// Credit `units` of completed work and emit a throttled `log::info!` line when both
    /// the time interval has elapsed and the whole-number percentage has advanced.
    pub fn add(&self, units: u64) {
        if let Some(line) = self.record(units) {
            log::info!("{line}");
        }
    }

    /// Credit `units` and return the progress line to emit, if the throttle allows one.
    fn record(&self, units: u64) -> Option<String> {
        let done = self.done.fetch_add(units, Ordering::Relaxed) + units;
        if !self.enabled || self.total == 0 {
            return None;
        }
        let mut throttle = self.throttle.try_lock().ok()?;
        let now = Instant::now();
        let pct = self.percent(done);
        if now.duration_since(throttle.last_log) < self.interval || pct <= throttle.last_pct {
            return None;
        }
        throttle.last_log = now;
        throttle.last_pct = pct;
        let elapsed = self.start.elapsed();
        let head = format!(
            "{} progress: {pct}% ({done}/{} {}) elapsed={:.0?}",
            self.label, self.total, self.unit, elapsed
        );
        Some(match self.eta(done, elapsed) {
            Some(eta) => format!("{head} est_time_remaining={eta:.0?}"),
            None => head,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_is_monotonic_capped_and_zero_for_unknown_total() {
        let reporter = ProgressReporter::new("test", "blocks", 200, false, 0);
        assert_eq!(reporter.percent(0), 0);
        assert_eq!(reporter.percent(50), 25);
        assert_eq!(reporter.percent(200), 100);
        assert_eq!(reporter.percent(250), 100);

        let unknown = ProgressReporter::new("test", "blocks", 0, true, 0);
        assert_eq!(unknown.percent(1_000), 0);
    }

    #[test]
    fn eta_is_linear_and_shrinks_as_work_completes() {
        let reporter = ProgressReporter::new("test", "units", 1_000, false, 0);
        let elapsed = Duration::from_secs(10);
        let early = reporter.eta(100, elapsed).expect("eta at 10%");
        let late = reporter.eta(500, elapsed).expect("eta at 50%");
        assert!((early.as_secs_f64() - 90.0).abs() < 1.0);
        assert!((late.as_secs_f64() - 10.0).abs() < 1.0);
    }

    #[test]
    fn eta_is_none_before_progress_at_completion_or_for_unknown_total() {
        let reporter = ProgressReporter::new("test", "units", 1_000, false, 0);
        assert!(reporter.eta(0, Duration::from_secs(5)).is_none());
        assert!(reporter.eta(1_000, Duration::from_secs(5)).is_none());
        let unknown = ProgressReporter::new("test", "units", 0, false, 0);
        assert!(unknown.eta(10, Duration::from_secs(5)).is_none());
    }

    #[test]
    fn zero_interval_falls_back_to_the_default() {
        let reporter = ProgressReporter::new("test", "units", 100, true, 0);
        assert_eq!(
            reporter.interval,
            Duration::from_secs(DEFAULT_PROGRESS_INTERVAL_SECS)
        );
    }

    #[test]
    fn disabled_reporter_tallies_but_never_emits() {
        let reporter = ProgressReporter::new("test", "units", 100, false, 1);
        assert_eq!(reporter.record(40), None);
        assert_eq!(reporter.record(60), None);
        assert_eq!(reporter.done(), 100);
    }

    #[test]
    fn emitted_line_names_label_counts_unit_and_eta() {
        let reporter = ProgressReporter::with_zero_interval("LD", "work units", 1_000);
        let line = reporter.record(100).expect("10% line");
        assert!(
            line.starts_with("LD progress: 10% (100/1000 work units) elapsed="),
            "{line}"
        );
        assert!(line.contains("est_time_remaining="), "{line}");

        let done = reporter.record(900).expect("100% line");
        assert!(
            done.starts_with("LD progress: 100% (1000/1000 work units) elapsed="),
            "{done}"
        );
        assert!(!done.contains("est_time_remaining"), "{done}");
    }

    #[test]
    fn throttle_requires_a_higher_whole_percent() {
        let reporter = ProgressReporter::with_zero_interval("PCA", "blocks", 1_000);
        assert!(reporter.record(105).is_some());
        // 10.5% -> 10.9%: same whole percent, so no new line.
        assert_eq!(reporter.record(4), None);
        assert!(reporter.record(1).is_some());
        assert_eq!(reporter.done(), 110);
    }

    #[test]
    fn throttle_suppresses_lines_inside_the_interval() {
        let reporter = ProgressReporter::new("PCA", "blocks", 100, true, 3_600);
        for _ in 0..100 {
            assert_eq!(reporter.record(1), None);
        }
        assert_eq!(reporter.done(), 100);
    }

    #[test]
    fn add_logs_the_recorded_line_through_the_log_facade() {
        use crate::logging::{init_logging_with, reset_applied_logging_for_tests};
        use crate::run_log::{logging_test_lock, RunLogOutcome, RunLogPolicy, RunLogSession};
        use empiroar_settings::{resolve_settings, ExplicitSettings, ResolveInputs};

        let _serial = logging_test_lock();
        reset_applied_logging_for_tests();
        let snapshot = resolve_settings(ResolveInputs {
            env: &Default::default(),
            selected: None,
            explicit: ExplicitSettings::new(),
            quiet: false,
        })
        .unwrap();
        init_logging_with(&snapshot).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let session = RunLogSession::open(
            dir.path().to_str().unwrap(),
            "pca",
            "progress",
            RunLogPolicy::default(),
        );
        let reporter = ProgressReporter::with_zero_interval("PCA", "blocks", 4);
        reporter.add(1);
        reporter.add(3);
        session.finish(RunLogOutcome::Success);
        reset_applied_logging_for_tests();

        let contents =
            std::fs::read_to_string(dir.path().join("logs/pca_run__progress.log")).unwrap();
        let lines: Vec<_> = contents
            .lines()
            .filter(|line| line.contains("PCA progress:"))
            .collect();
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].contains("PCA progress: 25% (1/4 blocks)"));
        assert!(lines[1].contains("PCA progress: 100% (4/4 blocks)"));
    }
}
