//! Lifecycle driver for the offline meta-analysis replay path.
//!
//! [`MetaReplayDriver`] owns the source-and-sink lifecycle so the CLI handler
//! does not have to: a single `run()` call drives the source, finalizes the
//! sink, and returns a [`MetaRunOutcome`]. Replay soft-fails: an error during
//! drive or finalize becomes a failed outcome carrying `error_message`, never
//! an `Err`. A cancel, or a failed group whose staged rows could not be
//! discarded, aborts the sink and publishes nothing more; any other drive
//! error still finalizes, so the groups that completed stay published and
//! the outcome counts them.
//!
//! The driver depends on the abstract [`MetaSource`] trait rather than on a
//! concrete source type; production wires
//! [`crate::meta::parquet_source::ParquetGwasResultsSource`], tests inject
//! a mock that controls the drive outcome (success / drive-error /
//! finalize-error). New row sources (PLINK assoc, REGENIE HTPv4, ...) plug
//! in by implementing [`MetaSource`] without changes here.

use std::error::Error;

use crate::meta::parquet_source::{ParquetGwasResultsSource, UndiscardedStagedRows};
use crate::meta::replay_schedule::ReplaySchedule;
use crate::meta::sink::{MetaCounters, MetaRunOutcome, MetaSink};

/// Pluggable row source for [`MetaReplayDriver`]. The single method consumes
/// the source and drives the sink to completion (without finalizing it; the
/// driver owns the finalize step). Errors are propagated for the driver to
/// convert into a soft-fail [`MetaRunOutcome`].
pub trait MetaSource {
    fn drive(self: Box<Self>, sink: &mut MetaSink) -> Result<(), Box<dyn Error>>;
}

pub struct MetaReplayDriver {
    source: ReplaySource,
    sink: MetaSink,
    schedule: Option<ReplaySchedule>,
}

enum ReplaySource {
    Parquet(ParquetGwasResultsSource),
    Other(Box<dyn MetaSource>),
}

impl MetaReplayDriver {
    /// Construct a driver wrapping the canonical `ParquetGwasResultsSource`.
    /// The CLI handler always reaches for this; tests use [`Self::with_source`]
    /// to inject a mock.
    pub fn new(source: ParquetGwasResultsSource, sink: MetaSink) -> Self {
        Self {
            source: ReplaySource::Parquet(source),
            sink,
            schedule: None,
        }
    }

    /// Install the derived replay caps.
    ///
    /// The CLI calls this. A driver without it uses
    /// [`ReplaySchedule::from_threads`] on the current Rayon pool. Either
    /// way, spill runs go under the sink's run-scoped staging directory.
    pub fn with_schedule(mut self, schedule: ReplaySchedule) -> Self {
        self.schedule = Some(schedule);
        self
    }

    /// Construct a driver from an arbitrary [`MetaSource`]. Used by tests to
    /// inject deterministic success / failure behavior without a real
    /// Parquet tree.
    pub fn with_source(source: Box<dyn MetaSource>, sink: MetaSink) -> Self {
        Self {
            source: ReplaySource::Other(source),
            sink,
            schedule: None,
        }
    }

    /// Drive the source, finalize the sink, and return the unified
    /// [`MetaRunOutcome`].
    ///
    /// Never returns `Err`: internal errors become a failed outcome, so the
    /// caller always has counters to report.
    pub fn run(self) -> MetaRunOutcome {
        self.run_to_end().0
    }

    /// [`Self::run`], also saying how the sink ended.
    pub(crate) fn run_to_end(self) -> (MetaRunOutcome, ReplayEnd) {
        let MetaReplayDriver {
            source,
            mut sink,
            schedule,
        } = self;
        let driven = match (source, schedule) {
            (ReplaySource::Parquet(source), Some(schedule)) => {
                source.drive_in_run(&mut sink, schedule)
            }
            (ReplaySource::Parquet(source), None) => source.drive(&mut sink),
            (ReplaySource::Other(source), _) => source.drive(&mut sink),
        };
        if let Err(e) = driven {
            let error_message = format!("replay drive failed: {e}");
            log::error!("{}", error_message);
            // Finalize would publish what is still staged: a cancelled run's
            // groups, or a failed group whose staged rows were not deleted.
            let cancelled = empiroar_core::cancel::is_cancelled_message(&e.to_string());
            if cancelled || e.downcast_ref::<UndiscardedStagedRows>().is_some() {
                if let Err(abort_err) = sink.abort() {
                    log::error!("meta sink abort after drive error failed: {abort_err}");
                }
                let ended = if cancelled {
                    ReplayEnd::Cancelled
                } else {
                    ReplayEnd::Aborted
                };
                return (
                    MetaRunOutcome::failed(MetaCounters::default(), error_message),
                    ended,
                );
            }
            // Even on drive failure, attempt to finalize so any pending
            // pivot rows are flushed and the staging repo's compaction
            // runs. Counters reflect what made it through.
            let counters = match sink.finalize() {
                Ok(c) => c,
                Err(finalize_err) => {
                    log::error!("meta sink finalize after drive error also failed: {finalize_err}");
                    MetaCounters::default()
                }
            };
            return (
                MetaRunOutcome::failed(counters, error_message),
                ReplayEnd::Finalized,
            );
        }
        let outcome = match sink.finalize() {
            Ok(counters) => MetaRunOutcome::ok(counters),
            Err(e) => {
                let error_message = format!("meta sink finalize failed: {e}");
                log::error!("{}", error_message);
                MetaRunOutcome::failed(MetaCounters::default(), error_message)
            }
        };
        (outcome, ReplayEnd::Finalized)
    }
}

/// How [`MetaReplayDriver::run_to_end`] ended the sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReplayEnd {
    /// Finalized: every group that completed is published.
    Finalized,
    /// Aborted because the drive was cancelled.
    Cancelled,
    /// Aborted because a failed group's staged rows could not be discarded.
    Aborted,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::RegressionType;
    use crate::meta::aggregator::InverseVarianceFE;
    use crate::meta::cohort_resolver::CohortResolver;
    use crate::meta::input_row::MetaInputRow;
    use crate::meta::result_record::MetaResult;
    use crate::meta::sink::MinCohortFilter;
    use crate::results_repo::ResultsRepository;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// Repository whose `store_batch` always errors so a finalize-time
    /// error path can be exercised. Every other method is a no-op.
    struct FailingStoreRepo;

    impl ResultsRepository<MetaResult> for FailingStoreRepo {
        fn store_batch(&self, _: &[MetaResult]) -> Result<(), Box<dyn Error>> {
            Err("simulated store failure".into())
        }
        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
    }

    /// Repository whose `finalize` always errors. `store_batch` succeeds
    /// (records nothing) so the drive path can complete cleanly.
    struct FailingFinalizeRepo;

    impl ResultsRepository<MetaResult> for FailingFinalizeRepo {
        fn store_batch(&self, _: &[MetaResult]) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Err("simulated finalize failure".into())
        }
    }

    /// Recording repository that captures everything store_batch sees.
    /// Used by the success-path test.
    struct RecordingRepo {
        batches: Mutex<Vec<Vec<MetaResult>>>,
        finalizations: AtomicUsize,
    }
    impl RecordingRepo {
        fn new() -> Self {
            Self {
                batches: Mutex::new(Vec::new()),
                finalizations: AtomicUsize::new(0),
            }
        }
        fn total_records(&self) -> usize {
            self.batches.lock().unwrap().iter().map(Vec::len).sum()
        }
    }
    impl ResultsRepository<MetaResult> for RecordingRepo {
        fn store_batch(&self, results: &[MetaResult]) -> Result<(), Box<dyn Error>> {
            self.batches.lock().unwrap().push(results.to_vec());
            Ok(())
        }
        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            self.finalizations.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    /// Mock source whose `drive` either feeds the sink a preset set of
    /// rows or returns an error. Lets tests pin the soft-fail contract on
    /// each branch of `MetaReplayDriver::run` without touching real Parquet.
    enum DriveBehavior {
        Ok,
        Err(&'static str),
    }
    struct MockSource {
        behavior: DriveBehavior,
        rows: Vec<(
            &'static str,
            &'static str,
            &'static str,
            &'static str,
            f32,
            f32,
        )>,
    }

    impl MetaSource for MockSource {
        fn drive(self: Box<Self>, sink: &mut MetaSink) -> Result<(), Box<dyn Error>> {
            // Single (chrom, phenotype) group; the driver tests do not
            // exercise per-group flush boundaries (the parity test does).
            let phe: Arc<str> = Arc::from("phe");
            let chr: Arc<str> = Arc::from("chr1");
            let rows: Vec<MetaInputRow<'_>> = self
                .rows
                .iter()
                .map(|(sample_set, _phe, _chr, vid, beta, se)| MetaInputRow {
                    sample_set_id: sample_set,
                    variant_id: vid,
                    phenotype_id: &phe,
                    chrom: &chr,
                    position: 10,
                    beta: Some(*beta),
                    standard_error: Some(*se),
                    chi_square: None,
                    regression_type: RegressionType::ScoreTest,
                    n_samples: 1000,
                    n_cases: 100,
                    n_controls: 900,
                    n_alt_alleles: 500,
                    n_ref_alleles: 1500,
                    n_alt_cases: 50,
                    n_alt_controls: 450,
                    n_ref_cases: 50,
                    n_ref_controls: 450,
                    min_cell_count: 50,
                    p_value: 0.5,
                    p_value_absent: false,
                    error_kind: None,
                    unrecognized_error_kind: false,
                    unrecognized_regression_type: false,
                    effect_allele: Some("G"),
                })
                .collect();
            sink.accept(rows);
            sink.flush_block()?;
            match self.behavior {
                DriveBehavior::Ok => Ok(()),
                DriveBehavior::Err(msg) => Err(msg.into()),
            }
        }
    }

    fn build_sink_with_repo(repo: Arc<dyn ResultsRepository<MetaResult>>) -> MetaSink {
        let resolver = Arc::new(CohortResolver::new(vec![
            "pop1".to_string(),
            "pop2".to_string(),
        ]));
        let agg = Arc::new(InverseVarianceFE::new(resolver.clone()));
        MetaSink::new(
            agg,
            resolver,
            MinCohortFilter {
                min_cohorts: 2,
                require_all_cohorts: false,
                n_cohorts: 2,
            },
            repo,
            crate::meta::regression_allowlist::RegressionAllowlist::ALL,
        )
        .with_min_cohort_mcc(0)
    }

    #[test]
    fn run_returns_ok_outcome_when_drive_and_finalize_succeed() {
        let repo = Arc::new(RecordingRepo::new());
        let sink = build_sink_with_repo(repo.clone() as Arc<dyn ResultsRepository<MetaResult>>);
        let source = MockSource {
            behavior: DriveBehavior::Ok,
            rows: vec![
                ("pop1", "phe", "chr1", "chr1:10:A:G", 0.1, 0.05),
                ("pop2", "phe", "chr1", "chr1:10:A:G", 0.2, 0.05),
            ],
        };
        let outcome = MetaReplayDriver::with_source(Box::new(source), sink).run();
        assert!(outcome.error_message.is_none());
        assert_eq!(outcome.counters.n_meta_records, 1);
        assert_eq!(repo.total_records(), 1);
    }

    #[test]
    fn run_soft_fails_when_source_drive_errors_but_still_finalizes_sink() {
        // Drive errors out *after* feeding two rows that produce one meta
        // record. The driver still calls finalize so the recorded counters
        // and the staging repo's flush both reflect what made it through.
        let repo = Arc::new(RecordingRepo::new());
        let sink = build_sink_with_repo(repo.clone() as Arc<dyn ResultsRepository<MetaResult>>);
        let source = MockSource {
            behavior: DriveBehavior::Err("boom mid-drive"),
            rows: vec![
                ("pop1", "phe", "chr1", "chr1:10:A:G", 0.1, 0.05),
                ("pop2", "phe", "chr1", "chr1:10:A:G", 0.2, 0.05),
            ],
        };
        let outcome = MetaReplayDriver::with_source(Box::new(source), sink).run();
        let msg = outcome
            .error_message
            .as_deref()
            .expect("failed outcome carries an error_message");
        assert!(msg.contains("replay drive failed"));
        assert!(msg.contains("boom mid-drive"));
        // Counters must reflect the rows that made it through pre-error.
        assert_eq!(outcome.counters.n_meta_records, 1);
        assert_eq!(repo.total_records(), 1);
    }

    #[test]
    fn run_soft_fails_when_finalize_errors() {
        let repo = Arc::new(FailingFinalizeRepo) as Arc<dyn ResultsRepository<MetaResult>>;
        // Empty source so drive succeeds; finalize is the only Err path.
        let sink = build_sink_with_repo(repo);
        let source = MockSource {
            behavior: DriveBehavior::Ok,
            rows: vec![],
        };
        let outcome = MetaReplayDriver::with_source(Box::new(source), sink).run();
        let msg = outcome
            .error_message
            .as_deref()
            .expect("failed outcome carries an error_message");
        assert!(msg.contains("meta sink finalize failed"));
        assert!(msg.contains("simulated finalize failure"));
    }

    #[test]
    fn run_soft_fails_when_store_batch_errors_inside_flush() {
        // store_batch fires from sink.flush_block, which fires from drive_group.
        // The store error becomes a drive error, not a finalize error;
        // pin the wording so a future regression that swallows it surfaces.
        let repo = Arc::new(FailingStoreRepo) as Arc<dyn ResultsRepository<MetaResult>>;
        let sink = build_sink_with_repo(repo);
        let source = MockSource {
            behavior: DriveBehavior::Ok,
            rows: vec![
                ("pop1", "phe", "chr1", "chr1:10:A:G", 0.1, 0.05),
                ("pop2", "phe", "chr1", "chr1:10:A:G", 0.2, 0.05),
            ],
        };
        let outcome = MetaReplayDriver::with_source(Box::new(source), sink).run();
        let msg = outcome.error_message.as_deref().unwrap();
        assert!(msg.contains("simulated store failure"));
    }

    #[test]
    fn cancellation_does_not_finalize_partial_meta_output() {
        let repo = Arc::new(RecordingRepo::new());
        let sink = build_sink_with_repo(repo.clone() as Arc<dyn ResultsRepository<MetaResult>>);
        let source = MockSource {
            behavior: DriveBehavior::Err(empiroar_core::cancel::CANCELLED_MESSAGE),
            rows: vec![],
        };

        let outcome = MetaReplayDriver::with_source(Box::new(source), sink).run();

        assert!(outcome.error_message.is_some());
        assert_eq!(repo.finalizations.load(Ordering::Relaxed), 0);
        assert!(empiroar_core::cancel::is_cancelled_message(
            outcome.error_message.as_deref().unwrap()
        ));
    }
}
