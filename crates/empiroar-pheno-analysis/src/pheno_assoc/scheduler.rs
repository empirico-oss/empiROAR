//! Parallel pair-fit scheduling for the pheno-assoc engine.
//!
//! Given a resident response block and a predictor block (plus the shared
//! covariate design), the scheduler fans the (predictor x response) product out
//! across the global rayon pool through [`PairFitter`], records exceptions into
//! the shared ledger, tallies model counts, and offloads the block's rows to the
//! results repository as one batch **per response**.
//!
//! Pairs whose two axes are the same column are skipped and tallied rather than
//! fit (see [`crate::pheno_assoc::self_pair`]), so a block emits the product
//! *less* its diagonal.
//!
//! Parallelism is over predictors (coarse rayon tasks that keep the background
//! writer fed) while each task iterates the response block. Blocking the
//! response axis therefore shrinks per-task work without changing the task
//! granularity; the predictor block width should be sized at or above the pool
//! width to keep all workers busy (see the block-size guidance on the config).
//!
//! # Why fitting and staging are separate phases
//!
//! Output is partitioned on `(sample_set_id, response_id)`, but the parallel axis
//! is the *predictor*. Batching along the parallel axis therefore produced a
//! batch spanning every response partition, which the staging repository split
//! back apart into one single-row file per row: measured at 82,330 staged files
//! for 82,330 rows, ~580 MB written to produce 8.6 MB, since a one-row parquet
//! file of this schema is ~7.1 kB of almost pure footer.
//!
//! So the fan-out collects rows grouped by response position
//! ([`empiroar_results::merge_by_partition`]) and staging happens once the block
//! is fit, one `store_batch` per response. This costs no additional
//! synchronization: `ColumnBlockStream::for_each_block_prefetched` already
//! returns only after [`fit_block`] has fit every pair in the block, so a full
//! barrier exists at each block boundary either way -- accumulating to that same
//! point is free. The fit phase is also infallible (a failed fit is an error
//! *row*, never an `Err`), which is why only the staging phase returns a
//! `Result`.

use std::error::Error;
use std::sync::atomic::{AtomicUsize, Ordering};

use empiroar_regression::PValueFloor;
use empiroar_results::ResultsRepository;
use empiroar_results::{items_per_write_group, merge_by_partition, PartitionRows};
use empiroar_runtime::run_errors::{ErrorKind, ErrorLedger, ErrorRecorder};
use ndarray::Array2;
use rayon::prelude::*;

use crate::pheno_assoc::correlation_gate::CorrelationGate;
use crate::pheno_assoc::covariate_screen::BlockCovariateSelection;
use crate::pheno_assoc::pair_fitter::{PairFitBuffers, PairFitter};
use crate::pheno_assoc::profiling::{ChunkProfile, PhenoAssocProfiler};
use crate::pheno_assoc::results::{PhenoAssocResult, TestType};
use crate::pheno_assoc::self_covariate::{PairSelfExclusion, SelfCovariateExclusions};
use crate::pheno_assoc::self_pair::is_self_pair;
use crate::pheno_assoc::streaming::TypedColumn;
use crate::pheno_common::{pheno_error_kind_from_name, PhenoErrorKind, PhenoWorkUnit};

/// Immutable per-run context shared by every scheduled block: the covariate
/// design, its validity mask, and the scalar fit parameters. Borrowed for the
/// lifetime of the run so blocks never copy it.
pub(crate) struct FitContext<'a> {
    pub sample_set_id: &'a str,
    pub covariates: &'a Array2<f64>,
    pub covariate_valid: &'a [bool],
    /// Name -> covariate-column map resolved once per run, used to drop a
    /// covariate from a pair whose own predictor/response is that covariate.
    /// Empty when no covariate name can ever collide, which keeps the per-pair
    /// lookup a single `is_empty` branch.
    pub self_covariate_exclusions: &'a SelfCovariateExclusions,
    pub min_samples: usize,
    pub logistic_ols_fallback: bool,
    /// Reporting floor applied to every p-value column, resolved once per run
    /// from the config so no worker re-derives it.
    pub p_value_floor: PValueFloor,
    /// The preflight gate, resolved and range-validated once per run from the
    /// config (see `PhenoAssocConfig::effective_correlation_gate`) so no worker
    /// re-checks a threshold. Disabled declines nothing.
    pub correlation_gate: CorrelationGate,
}

/// Running tallies accumulated across all scheduled blocks. All fields are
/// atomic so the rayon fit closure can update them from any worker.
#[derive(Default)]
pub(crate) struct FitTallies {
    pub rows: AtomicUsize,
    pub linear: AtomicUsize,
    pub logistic: AtomicUsize,
    /// Pairs skipped because the predictor and response are the same column.
    /// Counted rather than inferred, so a consumer can reconcile the row count
    /// against the requested grid without re-deriving the axis intersection.
    pub self_pairs_skipped: AtomicUsize,
}

/// Rayon split floor for the predictor fan-out: aim for a handful of chunks per
/// worker so buffer allocation runs a bounded number of times per block while
/// leaving rayon enough chunks to steal against uneven per-pair fit cost. Never
/// zero (`par_chunks` requires a non-zero size).
fn min_predictors_per_chunk(n_predictors: usize) -> usize {
    const CHUNKS_PER_WORKER: usize = 4;
    let workers = rayon::current_num_threads().max(1);
    n_predictors.div_ceil(workers * CHUNKS_PER_WORKER).max(1)
}

/// Rows one write group may hold before the predictor axis is split.
///
/// ~1M rows is ~550 MB of [`PhenoAssocResult`] including its three heap id
/// strings -- large enough that every documented block shape is a single group
/// (512 x 512 = 262k rows), small enough that a 2048-on-both-axes block degrades
/// to five groups instead of staging 2.3 GB at once. See
/// [`items_per_write_group`].
const WRITE_GROUP_ROW_BUDGET: usize = 1_000_000;

/// Fits one predictor block against one resident response block.
///
/// Parallel over predictors, then stages the block's rows as one batch per
/// response so each batch lands in exactly one output partition (see the
/// module docs for why the two phases are split). Returns `Err` on the first
/// store failure so the runner can short-circuit and surface the underlying
/// error.
///
/// `covariate_selection` carries the per-response covariate screening decision,
/// positionally aligned with `responses`. It is read-only here: the runner
/// screens the whole block before this call, so every worker can consult it
/// without synchronization. [`BlockCovariateSelection::default`] (all `None`)
/// is the unscreened path.
pub(crate) fn fit_block<R: ResultsRepository<PhenoAssocResult> + ?Sized>(
    predictors: &[TypedColumn],
    responses: &[TypedColumn],
    ctx: &FitContext<'_>,
    covariate_selection: &BlockCovariateSelection<'_>,
    ledger: &ErrorLedger<PhenoWorkUnit, PhenoErrorKind, ()>,
    tallies: &FitTallies,
    profiler: &PhenoAssocProfiler,
    repo: &R,
) -> Result<(), Box<dyn Error>> {
    let min_chunk = min_predictors_per_chunk(predictors.len());
    profiler.record_block_shape(predictors.len(), responses.len(), min_chunk);

    // Bound the rows held between fit and stage. Every documented block shape is
    // a single group, so the default path adds no barrier beyond the one the
    // block loop already has.
    let group_width =
        items_per_write_group(predictors.len(), responses.len(), WRITE_GROUP_ROW_BUDGET);
    for group in predictors.chunks(group_width) {
        empiroar_core::cancel::check_cancelled()?;
        let fitted = fit_predictor_group(
            group,
            responses,
            ctx,
            covariate_selection,
            ledger,
            tallies,
            profiler,
        )?;
        stage_by_response(fitted, responses.len(), profiler, repo)?;
    }
    Ok(())
}

/// Phase 1: fit every (predictor, response) pair in `group`, returning one
/// response-keyed row set per rayon chunk.
///
/// Infallible by construction -- a fit that cannot produce an estimate produces
/// an error *row* (see `PairFitter::row_exception`), never an `Err` -- so this
/// returns the rows directly rather than a `Result`. Exceptions, model tallies,
/// and per-pair timings are recorded here as they happen; only the write is
/// deferred.
fn fit_predictor_group(
    group: &[TypedColumn],
    responses: &[TypedColumn],
    ctx: &FitContext<'_>,
    covariate_selection: &BlockCovariateSelection<'_>,
    ledger: &ErrorLedger<PhenoWorkUnit, PhenoErrorKind, ()>,
    tallies: &FitTallies,
    profiler: &PhenoAssocProfiler,
) -> Result<Vec<PartitionRows<PhenoAssocResult>>, empiroar_core::cancel::Cancelled> {
    // Derived from the group, not the whole block: a split block's groups are
    // narrower than the block, and reusing the block's floor would hand each
    // group coarser chunks than the pool can steal against.
    let min_chunk = min_predictors_per_chunk(group.len());
    // `par_chunks` rather than `par_iter().with_min_len(..)`: the cohort-sized
    // fit buffers are allocated once per chunk and reused across every predictor
    // in it (a filled buffer set is fully overwritten per pair -- `fill_cohort`
    // rewrites rows `0..n` and only `..n` slices are read). Expressing the chunk
    // explicitly makes that reuse structural. A `try_for_each_init`
    // form would depend on `with_min_len` to stop rayon splitting toward one element
    // per job and re-running `init` at nearly every split; measured, a
    // 256-predictor block still allocated ~one buffer set per predictor without
    // it. Allocation churn was never the wall-clock bottleneck (the per-pair fit
    // dominates), but it did mean an allocate-then-memset of `master_n`-sized
    // designs per predictor.
    //
    // The chunk floor still leaves several chunks per worker so rayon can steal
    // against the uneven per-pair cost (IRLS vs OLS).
    group
        .par_chunks(min_chunk)
        .map(|chunk| {
            empiroar_core::cancel::check_cancelled()?;
            let mut buffers = PairFitBuffers::new(ctx.covariates.nrows(), ctx.covariates.ncols());
            // One chunk's worth of timings, accumulated without any
            // synchronization and folded into shared state once at the end of
            // this closure. The fold granularity is deliberately per chunk (not
            // per pair): a pair-level fold would put every worker on the same
            // cache lines once per pair -- ~838k times at production shape -- and
            // risk making the instrument the bottleneck it exists to find.
            let mut chunk_profile = ChunkProfile::new();
            let mut rows = PartitionRows::with_capacity(responses.len(), chunk.len());

            for predictor in chunk {
                // The predictor's own name lookup is invariant across the
                // response loop, so resolve it once per predictor rather than
                // once per pair.
                let predictor_exclusion =
                    ctx.self_covariate_exclusions.for_predictor(&predictor.id);
                for (response_position, response) in responses.iter().enumerate() {
                    // A column regressed on itself has no model: skip the pair
                    // outright rather than emitting a degenerate row. See
                    // `self_pair` for why this is not an error row.
                    if is_self_pair(&predictor.id, &response.id) {
                        tallies.self_pairs_skipped.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let self_excluded_covariates = predictor_exclusion.with_response(&response.id);
                    let fitter = PairFitter {
                        predictor_id: &predictor.id,
                        response_id: &response.id,
                        sample_set_id: ctx.sample_set_id,
                        // Only the response type selects the regression (the fitter
                        // projects it through `ModelKind::for_response`); the
                        // predictor type is carried through for reporting and
                        // case/control counting.
                        response_kind: response.kind,
                        predictor: &predictor.column.values,
                        predictor_missing: &predictor.column.missing,
                        predictor_kind: predictor.kind,
                        predictor_mean: predictor.column.mean,
                        predictor_sd: predictor.column.sd,
                        response: &response.column.values,
                        response_missing: &response.column.missing,
                        // Computed once at load, on the same master intersection the
                        // predictor's pair is; discarded until now.
                        response_mean: response.column.mean,
                        response_sd: response.column.sd,
                        covariates: ctx.covariates,
                        covariate_valid: ctx.covariate_valid,
                        kept_covariate_indices: covariate_selection.at(response_position),
                        self_excluded_covariates,
                        min_samples: ctx.min_samples,
                        logistic_ols_fallback: ctx.logistic_ols_fallback,
                        p_value_floor: ctx.p_value_floor,
                        correlation_gate: ctx.correlation_gate,
                    };
                    let (row, phases) = fitter.fit_with_buffers_profiled(&mut buffers);
                    chunk_profile.add_pair(&predictor.id, &response.id, phases);
                    record_row_error(ledger, &row);
                    record_self_exclusion(ledger, &row, self_excluded_covariates);
                    match row.test_type {
                        TestType::Logistic => tallies.logistic.fetch_add(1, Ordering::Relaxed),
                        TestType::Linear => tallies.linear.fetch_add(1, Ordering::Relaxed),
                    };
                    rows.push(response_position, row);
                }
            }

            tallies.rows.fetch_add(rows.len(), Ordering::Relaxed);
            profiler.fold_chunk(chunk_profile);
            Ok(rows)
        })
        .collect()
}

/// Phase 2: merge the per-chunk row sets and stage one batch per response.
///
/// Each batch carries a single `response_id`, which is the whole output
/// partition key besides the run-constant `sample_set_id` -- so the staging
/// repository's `group_by_partition` yields exactly one group per call and
/// writes one file per response instead of one per row.
fn stage_by_response<R: ResultsRepository<PhenoAssocResult> + ?Sized>(
    fitted: Vec<PartitionRows<PhenoAssocResult>>,
    n_responses: usize,
    profiler: &PhenoAssocProfiler,
    repo: &R,
) -> Result<(), Box<dyn Error>> {
    let mut block_profile = ChunkProfile::new();
    let result = stage_batches(fitted, n_responses, &mut block_profile, repo);
    // Folded before propagating a store failure so it does not silently discard
    // the staging measurements taken up to that point.
    profiler.fold_chunk(block_profile);
    result
}

/// The staging loop itself, split out so [`stage_by_response`] can fold its
/// measurements on both the success and failure paths without duplicating the
/// fold.
fn stage_batches<R: ResultsRepository<PhenoAssocResult> + ?Sized>(
    fitted: Vec<PartitionRows<PhenoAssocResult>>,
    n_responses: usize,
    block_profile: &mut ChunkProfile,
    repo: &R,
) -> Result<(), Box<dyn Error>> {
    for (_, rows) in merge_by_partition(fitted, n_responses) {
        let store_guard = PhenoAssocProfiler::start();
        let stored = repo.store_batch(&rows);
        block_profile.record_store_batch(store_guard, rows.len());
        stored?;
    }
    Ok(())
}

/// Record a row's error into the shared ledger, keyed by (predictor, response).
fn record_row_error(
    ledger: &ErrorLedger<PhenoWorkUnit, PhenoErrorKind, ()>,
    row: &PhenoAssocResult,
) {
    let Some(kind_name) = row.error_kind.as_deref() else {
        return;
    };
    let Some(kind) = pheno_error_kind_from_name(kind_name) else {
        return;
    };
    let unit = PhenoWorkUnit::new(&row.predictor_id, &row.response_id);
    ledger.record(&unit, kind, row.error_details.as_deref());
}

/// Record a self-covariate exclusion that the row's single `error_kind` slot
/// could not carry.
///
/// The row surfaces only the winning exception (see
/// `PairFitter::row_exception`: a fit-time exception outranks self-exclusion),
/// so without this the ledger's `exceptions_per_kind` would undercount
/// `self_covariate_excluded` exactly on the rows where a covariate was dropped
/// *and* the fit hit its own trouble — the hardest rows to triage. Recording
/// here keeps the run-level count equal to the number of pairs that actually
/// lost a covariate, independent of the row's one-slot limit.
///
/// Skipped when the row already reports the exclusion, so the count is not
/// doubled.
fn record_self_exclusion(
    ledger: &ErrorLedger<PhenoWorkUnit, PhenoErrorKind, ()>,
    row: &PhenoAssocResult,
    self_excluded: PairSelfExclusion,
) {
    if self_excluded.is_empty() {
        return;
    }
    let already_reported =
        row.error_kind.as_deref() == Some(PhenoErrorKind::SelfCovariateExcluded.serde_name());
    if already_reported {
        return;
    }
    let unit = PhenoWorkUnit::new(&row.predictor_id, &row.response_id);
    // The row's `error_details` describe the *winning* exception, so reusing them
    // here would file the fallback's IRLS cause under the exclusion kind. Name
    // the collision instead.
    let detail = format!(
        "predictor '{}' / response '{}': a covariate was excluded because it is \
         the pair's own axis",
        row.predictor_id, row.response_id
    );
    ledger.record(
        &unit,
        PhenoErrorKind::SelfCovariateExcluded,
        Some(detail.as_str()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pheno_common::{AlignedColumn, ColumnKind};
    use ndarray::Array1;
    use std::sync::Mutex;

    /// In-memory results repository capturing every stored row for assertions,
    /// plus the batch boundaries.
    ///
    /// Batch boundaries are the point of the two-phase scheduler: a batch
    /// spanning more than one `response_id` is what the staging repository fans
    /// out into one file per row, so `batches` is the observable that pins the
    /// fix. `rows` keeps the flat view the row-level assertions use.
    #[derive(Default)]
    struct CapturingRepo {
        rows: Mutex<Vec<PhenoAssocResult>>,
        batches: Mutex<Vec<Vec<PhenoAssocResult>>>,
    }

    impl CapturingRepo {
        /// Distinct `response_id`s per batch, in call order. Every entry must be
        /// `1`: a batch is a staged file, and a staged file belongs to exactly one
        /// response partition.
        fn response_ids_per_batch(&self) -> Vec<usize> {
            self.batches
                .lock()
                .unwrap()
                .iter()
                .map(|batch| {
                    batch
                        .iter()
                        .map(|r| r.response_id.as_str())
                        .collect::<std::collections::HashSet<_>>()
                        .len()
                })
                .collect()
        }
    }

    impl ResultsRepository<PhenoAssocResult> for CapturingRepo {
        fn store_batch(&self, results: &[PhenoAssocResult]) -> Result<(), Box<dyn Error>> {
            self.rows.lock().unwrap().extend(results.iter().cloned());
            self.batches.lock().unwrap().push(results.to_vec());
            Ok(())
        }
        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
    }

    /// Repository whose `store_batch` fails on the Nth call, so the scheduler's
    /// short-circuit and its measurement-fold-before-return can both be pinned.
    struct FailingRepo {
        fail_on_call: usize,
        calls: AtomicUsize,
    }

    impl FailingRepo {
        fn new(fail_on_call: usize) -> Self {
            Self {
                fail_on_call,
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl ResultsRepository<PhenoAssocResult> for FailingRepo {
        fn store_batch(&self, _results: &[PhenoAssocResult]) -> Result<(), Box<dyn Error>> {
            let call = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
            if call == self.fail_on_call {
                return Err("staging exploded".into());
            }
            Ok(())
        }
        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
    }

    fn typed(id: &str, kind: ColumnKind, values: Vec<f64>) -> TypedColumn {
        let n = values.len();
        TypedColumn {
            id: id.to_string(),
            kind,
            column: AlignedColumn::from_raw(Array1::from(values), vec![false; n], false),
        }
    }

    fn predictor(id: &str) -> TypedColumn {
        typed(id, ColumnKind::Quantitative, vec![0.0, 1.0, 2.0, 3.0, 4.0])
    }

    fn qt_response(id: &str) -> TypedColumn {
        typed(id, ColumnKind::Quantitative, vec![1.0, 3.0, 2.0, 5.0, 4.0])
    }

    /// No covariate names, so no axis can ever collide: the zero-overhead path
    /// every scheduler test here takes (these fixtures have no covariates).
    fn no_self_exclusions() -> &'static SelfCovariateExclusions {
        static EMPTY: std::sync::OnceLock<SelfCovariateExclusions> = std::sync::OnceLock::new();
        EMPTY.get_or_init(|| SelfCovariateExclusions::resolve(&[]))
    }

    fn context<'a>(covariates: &'a Array2<f64>, valid: &'a [bool]) -> FitContext<'a> {
        FitContext {
            sample_set_id: "all",
            covariates,
            covariate_valid: valid,
            self_covariate_exclusions: no_self_exclusions(),
            min_samples: 3,
            logistic_ols_fallback: false,
            p_value_floor: PValueFloor::default(),
            correlation_gate: CorrelationGate::disabled(),
        }
    }

    #[test]
    fn cancelled_block_stages_no_pair_rows() {
        const CHILD: &str = "EMPIROAR_PHENO_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "pheno_assoc::scheduler::tests::cancelled_block_stages_no_pair_rows",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                empiroar_core::cancel::reset_cancel();
            }
        }
        let _reset = Reset;
        empiroar_core::cancel::request_cancel();
        let predictors = vec![predictor("p")];
        let responses = vec![qt_response("r")];
        let covariates = Array2::<f64>::zeros((5, 0));
        let ctx = context(&covariates, &[true; 5]);
        let ledger = ErrorLedger::new(None);
        let tallies = FitTallies::default();
        let repo = CapturingRepo::default();

        let err = fit_block(
            &predictors,
            &responses,
            &ctx,
            &BlockCovariateSelection::default(),
            &ledger,
            &tallies,
            &PhenoAssocProfiler::new(),
            &repo,
        )
        .expect_err("cancelled block");

        assert!(empiroar_core::cancel::is_cancelled_message(
            &err.to_string()
        ));
        assert!(repo.rows.lock().unwrap().is_empty());
    }

    #[test]
    fn min_predictors_per_chunk_is_never_zero_and_shrinks_with_the_block() {
        // Empty and single-predictor blocks must still yield a valid `min_len`
        // of 1 (rayon rejects 0).
        assert_eq!(min_predictors_per_chunk(0), 1);
        assert_eq!(min_predictors_per_chunk(1), 1);

        // A block no wider than the split budget stays at one predictor per
        // chunk (rayon keeps full stealing granularity).
        let budget = rayon::current_num_threads().max(1) * 4;
        assert_eq!(min_predictors_per_chunk(budget), 1);

        // Beyond the budget the floor grows so `init` (and buffer allocation)
        // runs a bounded number of times regardless of block width.
        assert!(min_predictors_per_chunk(budget * 4) >= 4);
        assert!(
            min_predictors_per_chunk(budget * 8) >= min_predictors_per_chunk(budget * 4),
            "wider blocks coarsen at least as much"
        );
    }

    #[test]
    fn fit_block_produces_one_row_per_pair() {
        let predictors = vec![predictor("p1"), predictor("p2")];
        let responses = vec![qt_response("r1"), qt_response("r2"), qt_response("r3")];
        let covariates = Array2::<f64>::zeros((5, 0));
        let ctx = context(&covariates, &[true; 5]);
        let ledger = ErrorLedger::new(None);
        let tallies = FitTallies::default();
        let repo = CapturingRepo::default();

        fit_block(
            &predictors,
            &responses,
            &ctx,
            &BlockCovariateSelection::default(),
            &ledger,
            &tallies,
            &PhenoAssocProfiler::new(),
            &repo,
        )
        .expect("fit");

        // 2 predictors x 3 responses = 6 rows, all linear.
        assert_eq!(tallies.rows.load(Ordering::Relaxed), 6);
        assert_eq!(tallies.linear.load(Ordering::Relaxed), 6);
        assert_eq!(tallies.logistic.load(Ordering::Relaxed), 0);
        assert_eq!(repo.rows.lock().unwrap().len(), 6);
        assert_eq!(
            tallies.self_pairs_skipped.load(Ordering::Relaxed),
            0,
            "disjoint axes have no diagonal to skip"
        );
    }

    /// An overlapping predictor/response axis must emit no diagonal row. Before
    /// self-pair skipping, `p_shared` against `p_shared` was fit and written as
    /// a degenerate `r = 1` row with `p` at the reporting floor.
    #[test]
    fn fit_block_skips_the_diagonal_and_tallies_it() {
        let predictors = vec![predictor("p_shared"), predictor("p_only")];
        let responses = vec![
            qt_response("p_shared"),
            qt_response("r_only"),
            qt_response("r_other"),
        ];
        let covariates = Array2::<f64>::zeros((5, 0));
        let ctx = context(&covariates, &[true; 5]);
        let ledger = ErrorLedger::new(None);
        let tallies = FitTallies::default();
        let repo = CapturingRepo::default();

        fit_block(
            &predictors,
            &responses,
            &ctx,
            &BlockCovariateSelection::default(),
            &ledger,
            &tallies,
            &PhenoAssocProfiler::new(),
            &repo,
        )
        .expect("fit");

        // 2 x 3 = 6 pairs, of which exactly one is the diagonal.
        assert_eq!(tallies.self_pairs_skipped.load(Ordering::Relaxed), 1);
        assert_eq!(tallies.rows.load(Ordering::Relaxed), 5);

        let rows = repo.rows.lock().unwrap();
        assert_eq!(rows.len(), 5, "the diagonal pair is never staged");
        assert!(
            !rows.iter().any(|r| r.predictor_id == r.response_id),
            "no row may have the same column on both axes"
        );
        assert!(
            rows.iter()
                .any(|r| r.predictor_id == "p_shared" && r.response_id == "r_only"),
            "a shared column is still fit against the columns it differs from"
        );
        assert!(
            rows.iter()
                .any(|r| r.predictor_id == "p_only" && r.response_id == "p_shared"),
            "a shared column is still a valid response for a different predictor"
        );
    }

    /// A self-pair is skipped before the fitter runs, so it must not land in the
    /// error ledger either: nothing was attempted, so there is no failure to
    /// report.
    #[test]
    fn a_skipped_self_pair_records_no_error() {
        let predictors = vec![predictor("shared")];
        let responses = vec![qt_response("shared")];
        let covariates = Array2::<f64>::zeros((5, 0));
        let ctx = context(&covariates, &[true; 5]);
        let ledger = ErrorLedger::new(None);
        let tallies = FitTallies::default();
        let repo = CapturingRepo::default();

        fit_block(
            &predictors,
            &responses,
            &ctx,
            &BlockCovariateSelection::default(),
            &ledger,
            &tallies,
            &PhenoAssocProfiler::new(),
            &repo,
        )
        .expect("a block that is entirely diagonal must still succeed");

        assert_eq!(tallies.rows.load(Ordering::Relaxed), 0);
        assert_eq!(tallies.linear.load(Ordering::Relaxed), 0);
        assert_eq!(tallies.self_pairs_skipped.load(Ordering::Relaxed), 1);
        assert!(repo.rows.lock().unwrap().is_empty());

        let summary = ledger.drain_into_summary();
        assert_eq!(summary.totals.n_rows_with_exceptions, 0);
        assert_eq!(summary.totals.work_units_with_failures, 0);
    }

    /// The write-amplification fix, stated as an invariant: a batch handed to
    /// staging carries exactly one `response_id`.
    ///
    /// This is what makes a staged file hold `n_predictors` rows instead of one.
    /// Before the two-phase split, the scheduler batched per *predictor* across
    /// all responses, so a P x R block issued P batches of R responses each and
    /// staging split every one back into R single-row files (measured: 82,330
    /// files for 82,330 rows). The batch count must therefore be R, not P.
    #[test]
    fn each_staged_batch_holds_exactly_one_response() {
        // More predictors than responses, and more predictors than the rayon
        // chunk floor, so rows for one response are produced by several workers
        // and must still merge into a single batch.
        let predictors: Vec<TypedColumn> = (0..64).map(|i| predictor(&format!("p{i}"))).collect();
        let responses = vec![qt_response("r1"), qt_response("r2"), qt_response("r3")];
        let covariates = Array2::<f64>::zeros((5, 0));
        let ctx = context(&covariates, &[true; 5]);
        let ledger = ErrorLedger::new(None);
        let tallies = FitTallies::default();
        let repo = CapturingRepo::default();

        fit_block(
            &predictors,
            &responses,
            &ctx,
            &BlockCovariateSelection::default(),
            &ledger,
            &tallies,
            &PhenoAssocProfiler::new(),
            &repo,
        )
        .expect("fit");

        let per_batch = repo.response_ids_per_batch();
        assert_eq!(
            per_batch.len(),
            responses.len(),
            "one batch per response, not one per predictor: got {} batches for {} predictors \
             and {} responses",
            per_batch.len(),
            predictors.len(),
            responses.len()
        );
        assert!(
            per_batch.iter().all(|&n| n == 1),
            "every batch must carry a single response_id (staging partitions on it); got {per_batch:?}"
        );

        // Each batch holds every predictor's row for its response, so the staged
        // file is `n_predictors` rows deep rather than one.
        for batch in repo.batches.lock().unwrap().iter() {
            assert_eq!(batch.len(), predictors.len());
        }
        assert_eq!(tallies.rows.load(Ordering::Relaxed), 64 * 3);
    }

    /// A store failure must abort the block rather than staging the remaining
    /// responses, so the runner surfaces the first error and the output does not
    /// gain rows written after a failure.
    #[test]
    fn a_store_failure_short_circuits_the_block() {
        let predictors = vec![predictor("p1"), predictor("p2")];
        let responses = vec![qt_response("r1"), qt_response("r2"), qt_response("r3")];
        let covariates = Array2::<f64>::zeros((5, 0));
        let ctx = context(&covariates, &[true; 5]);
        let ledger = ErrorLedger::new(None);
        let tallies = FitTallies::default();
        let repo = FailingRepo::new(2);

        let err = fit_block(
            &predictors,
            &responses,
            &ctx,
            &BlockCovariateSelection::default(),
            &ledger,
            &tallies,
            &PhenoAssocProfiler::new(),
            &repo,
        )
        .expect_err("a store failure must propagate");
        assert!(err.to_string().contains("staging exploded"));

        assert_eq!(
            repo.calls.load(Ordering::Relaxed),
            2,
            "staging must stop at the failing batch rather than continuing to the third response"
        );
    }

    /// The row budget is a memory guard, not a correctness one: splitting the
    /// predictor axis into write groups must not change which rows are produced,
    /// and each group's batches must still be single-response.
    #[test]
    fn write_group_splitting_preserves_rows_and_batch_purity() {
        // A budget of 4 rows against 2 responses gives 2 predictors per group,
        // so 6 predictors split into 3 groups.
        assert_eq!(items_per_write_group(6, 2, 4), 2);

        let predictors: Vec<TypedColumn> = (0..6).map(|i| predictor(&format!("p{i}"))).collect();
        let responses = vec![qt_response("r1"), qt_response("r2")];
        let covariates = Array2::<f64>::zeros((5, 0));
        let ctx = context(&covariates, &[true; 5]);
        let ledger = ErrorLedger::new(None);
        let tallies = FitTallies::default();
        let repo = CapturingRepo::default();

        // Exercised through the private group loop rather than `fit_block`, whose
        // budget is a constant sized so no realistic block ever splits.
        let group_width = items_per_write_group(predictors.len(), responses.len(), 4);
        for group in predictors.chunks(group_width) {
            let fitted = fit_predictor_group(
                group,
                &responses,
                &ctx,
                &BlockCovariateSelection::default(),
                &ledger,
                &tallies,
                &PhenoAssocProfiler::new(),
            )
            .expect("fit group");
            stage_by_response(fitted, responses.len(), &PhenoAssocProfiler::new(), &repo)
                .expect("stage");
        }

        assert_eq!(tallies.rows.load(Ordering::Relaxed), 12, "6 x 2 rows");
        assert_eq!(repo.rows.lock().unwrap().len(), 12);
        let per_batch = repo.response_ids_per_batch();
        assert_eq!(
            per_batch.len(),
            6,
            "3 write groups x 2 responses = 6 batches"
        );
        assert!(
            per_batch.iter().all(|&n| n == 1),
            "splitting must not merge responses into a batch; got {per_batch:?}"
        );
    }

    #[test]
    fn fit_block_covers_full_product_pairs() {
        let predictors = vec![predictor("p1"), predictor("p2")];
        let responses = vec![qt_response("r1"), qt_response("r2")];
        let covariates = Array2::<f64>::zeros((5, 0));
        let ctx = context(&covariates, &[true; 5]);
        let ledger = ErrorLedger::new(None);
        let tallies = FitTallies::default();
        let repo = CapturingRepo::default();

        fit_block(
            &predictors,
            &responses,
            &ctx,
            &BlockCovariateSelection::default(),
            &ledger,
            &tallies,
            &PhenoAssocProfiler::new(),
            &repo,
        )
        .expect("fit");

        let rows = repo.rows.lock().unwrap();
        let mut pairs: Vec<(String, String)> = rows
            .iter()
            .map(|r| (r.predictor_id.clone(), r.response_id.clone()))
            .collect();
        pairs.sort();
        assert_eq!(
            pairs,
            vec![
                ("p1".to_string(), "r1".to_string()),
                ("p1".to_string(), "r2".to_string()),
                ("p2".to_string(), "r1".to_string()),
                ("p2".to_string(), "r2".to_string()),
            ]
        );
    }

    /// The scheduler must route each axis's detected type to the right place:
    /// the response type picks the model (and the `test_type` tally), while the
    /// predictor type only lands on the row. A binary predictor against a
    /// quantitative response is still a linear fit.
    #[test]
    fn response_type_picks_the_model_and_predictor_type_is_reported() {
        let predictors = vec![
            typed(
                "bin_pred",
                ColumnKind::Binary,
                vec![0.0, 0.0, 1.0, 1.0, 1.0],
            ),
            predictor("qt_pred"),
        ];
        let responses = vec![
            qt_response("qt_resp"),
            typed("bt_resp", ColumnKind::Binary, vec![0.0, 1.0, 0.0, 1.0, 1.0]),
        ];
        let covariates = Array2::<f64>::zeros((5, 0));
        let ctx = context(&covariates, &[true; 5]);
        let ledger = ErrorLedger::new(None);
        let tallies = FitTallies::default();
        let repo = CapturingRepo::default();

        fit_block(
            &predictors,
            &responses,
            &ctx,
            &BlockCovariateSelection::default(),
            &ledger,
            &tallies,
            &PhenoAssocProfiler::new(),
            &repo,
        )
        .expect("fit");

        // 2 predictors x 1 QT response => 2 linear; x 1 binary response => 2
        // logistic. The predictor's own type never shifts this split.
        assert_eq!(tallies.linear.load(Ordering::Relaxed), 2);
        assert_eq!(tallies.logistic.load(Ordering::Relaxed), 2);

        let rows = repo.rows.lock().unwrap();
        for row in rows.iter() {
            let expected_type = if row.predictor_id == "bin_pred" {
                ColumnKind::Binary
            } else {
                ColumnKind::Quantitative
            };
            assert_eq!(
                row.predictor_type, expected_type,
                "predictor type must round-trip onto the row for {}",
                row.predictor_id
            );
            let expected_test = if row.response_id == "bt_resp" {
                TestType::Logistic
            } else {
                TestType::Linear
            };
            assert_eq!(row.test_type, expected_test);
        }

        // Only the binary predictor carries a predictor case/control split.
        let binary_rows: Vec<_> = rows
            .iter()
            .filter(|r| r.predictor_id == "bin_pred")
            .collect();
        assert_eq!(binary_rows.len(), 2);
        for row in binary_rows {
            assert_eq!(row.n_predictor_cases, Some(3));
            assert_eq!(row.n_predictor_controls, Some(2));
        }
        assert!(
            rows.iter()
                .filter(|r| r.predictor_id == "qt_pred")
                .all(|r| r.n_predictor_cases.is_none()),
            "quantitative predictors have no case/control split"
        );
    }
}
