//! Per-step wall-clock timing.
//!
//! The issue asks for a timing breakdown per pipeline step, surfaced to the
//! Python caller. That is a cross-cutting concern, so it is a value the pipeline
//! functions *return* rather than something they log: a caller that wants the
//! numbers gets them typed, and a caller that does not pays nothing. Nothing here
//! measures itself — [`StepTimings`] is a recorder handed a duration, which keeps
//! the pipeline code free of timing branches.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// One named step and how long it took.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepTiming {
    /// Step name, stable enough for a Python caller to key on.
    pub step: String,
    /// Wall-clock seconds.
    pub seconds: f64,
}

/// An ordered timing breakdown.
///
/// Insertion order is preserved and is the pipeline's execution order, so the
/// serialised form reads top to bottom as the run happened. Repeated names are
/// allowed and kept distinct (a per-chromosome step appears once per
/// chromosome), because collapsing them would lose exactly the detail that makes
/// the breakdown useful at 500k samples.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StepTimings {
    steps: Vec<StepTiming>,
}

impl StepTimings {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a completed step.
    pub fn record(&mut self, step: impl Into<String>, elapsed: Duration) {
        self.steps.push(StepTiming {
            step: step.into(),
            seconds: elapsed.as_secs_f64(),
        });
    }

    /// Run `f`, record how long it took under `step`, and return its value.
    ///
    /// Timing is recorded even when `f` fails, because a step that took nine
    /// minutes and then errored is the case where the number matters most. The
    /// closure's `Result` is returned untouched.
    pub fn time<T, E>(
        &mut self,
        step: impl Into<String>,
        f: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        let start = Instant::now();
        let out = f();
        self.record(step, start.elapsed());
        out
    }

    /// Absorb another breakdown, prefixing each of its step names.
    ///
    /// This is how the cohort orchestrator folds a sub-pipeline's timings in
    /// without the sub-pipeline knowing it is nested.
    pub fn extend_prefixed(&mut self, prefix: &str, other: StepTimings) {
        self.steps
            .extend(other.steps.into_iter().map(|t| StepTiming {
                step: format!("{prefix}.{}", t.step),
                seconds: t.seconds,
            }));
    }

    pub fn steps(&self) -> &[StepTiming] {
        &self.steps
    }

    /// Total wall-clock across recorded steps.
    ///
    /// This is a sum of the recorded steps, which is *not* the run's wall-clock
    /// when steps overlap; the orchestrator records its own total separately
    /// rather than deriving it from here.
    pub fn total_seconds(&self) -> f64 {
        self.steps.iter().map(|t| t.seconds).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_records_on_the_error_path_too() {
        let mut t = StepTimings::new();
        let out: std::result::Result<(), &str> = t.time("failing_step", || Err("boom"));
        assert_eq!(out, Err("boom"));
        assert_eq!(t.steps().len(), 1, "a failed step must still be timed");
        assert_eq!(t.steps()[0].step, "failing_step");
    }

    #[test]
    fn repeated_step_names_stay_distinct() {
        let mut t = StepTimings::new();
        t.record("decode", Duration::from_millis(10));
        t.record("decode", Duration::from_millis(20));
        assert_eq!(t.steps().len(), 2);
        assert!((t.total_seconds() - 0.03).abs() < 1e-9);
    }

    #[test]
    fn nested_timings_are_prefixed_in_order() {
        let mut inner = StepTimings::new();
        inner.record("plan", Duration::from_millis(1));
        inner.record("write", Duration::from_millis(2));
        let mut outer = StepTimings::new();
        outer.record("load", Duration::from_millis(5));
        outer.extend_prefixed("chr1", inner);
        let names: Vec<&str> = outer.steps().iter().map(|s| s.step.as_str()).collect();
        assert_eq!(names, ["load", "chr1.plan", "chr1.write"]);
    }
}
