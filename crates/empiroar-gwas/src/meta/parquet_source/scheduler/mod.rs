//! Bounded `(chrom, phenotype)` scheduler for offline meta replay.
//!
//! Each in-flight group owns one [`ReplayWindow`]. Each cohort file feeds
//! it one decoded batch at a time; every row-group open and batch read
//! takes a permit from a process-wide GET budget. The group's counters
//! merge only after it returns `Ok`. A drive error cancels the flag the
//! other groups already poll, and those groups do not merge. A group that
//! fails, panics, or stops because a sibling failed deletes the rows it
//! staged, so finalize publishes only groups that finished. When that delete
//! fails the drive error is [`UndiscardedStagedRows`] and the driver aborts.
//! On an interrupt the delete is refused; the driver's abort or a finalize
//! that sees the cancel rolls staging back.

use std::collections::BTreeMap;
use std::error::Error;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use empiroar_core::cancel::Cancelled;
use log::info;

use crate::meta::replay_schedule::{
    get_budget, GetBudget, GetPermit, ReplaySchedule, DEFAULT_INFLIGHT_GETS,
};
use crate::meta::replay_window::{CohortContribution, ReplayWindow, ReplayWindowError};
use crate::meta::result_record::MetaResult;
use crate::meta::sink::{MetaCounters, MetaSink};
use crate::meta::sink_builder::meta_partition_key;
use empiroar_genotype_io::genetic_entity_repo::{CachedParquetFooter, ParquetFileLoader};
use empiroar_results::{ResultsRepository, StagingResultsRepository};

use super::arrow_batch::{
    open_meta_row_group_reader, MetaRowGroupBatch, MetaRowGroupReader, MetaRowGroupStream,
};
use super::row_view::MetaArrowBatch;
use super::{ColumnPresence, PartitionEntry};

/// How often a long run logs progress. 110,000 groups must not log per group.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(30);

/// One `(chrom, phenotype)` group's files, before its footers are read.
struct GroupPlan {
    chrom: Arc<str>,
    phenotype_id: Arc<str>,
    entries: Vec<PartitionEntry>,
}

impl GroupPlan {
    /// Read this group's footers, outside the GET budget. A failed read
    /// stays in its file's slot and fails the group when it opens. This runs
    /// on the dispatcher, so a panicking read fails every slot of this group
    /// instead of unwinding the drive.
    fn read_footers(self, shared: &SharedDrive) -> GroupJob {
        let paths: Vec<String> = self
            .entries
            .iter()
            .map(|entry| entry.parquet_relative_path.clone())
            .collect();
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            shared.loader.parquet_footers(&paths, DEFAULT_INFLIGHT_GETS)
        }));
        let footers = match read {
            Ok(Ok(footers)) if footers.len() == paths.len() => footers,
            Ok(Ok(footers)) => every_slot_failed(
                &paths,
                format!(
                    "parquet footer scan returned {} result(s) for {} path(s)",
                    footers.len(),
                    paths.len()
                ),
            ),
            Ok(Err(error)) => every_slot_failed(&paths, error.to_string()),
            Err(payload) => every_slot_failed(
                &paths,
                format!(
                    "the group's footer read panicked: {}",
                    panic_payload(&payload)
                ),
            ),
        };
        GroupJob {
            chrom: self.chrom,
            phenotype_id: self.phenotype_id,
            entries: self.entries,
            footers: HeldFooters::new(footers, &shared.footers_held),
        }
    }
}

fn every_slot_failed(paths: &[String], cause: String) -> Vec<Result<CachedParquetFooter, String>> {
    paths.iter().map(|_| Err(cause.clone())).collect()
}

/// A group whose footers are read, queued for or held by a worker.
struct GroupJob {
    chrom: Arc<str>,
    phenotype_id: Arc<str>,
    entries: Vec<PartitionEntry>,
    /// One read per entry, in entry order.
    footers: HeldFooters,
}

/// Footers one job holds, counted in a [`FooterGauge`] until dropped.
struct HeldFooters {
    footers: Vec<Result<CachedParquetFooter, String>>,
    gauge: Arc<FooterGauge>,
}

impl HeldFooters {
    fn new(footers: Vec<Result<CachedParquetFooter, String>>, gauge: &Arc<FooterGauge>) -> Self {
        let held = gauge.held.fetch_add(footers.len(), Ordering::Relaxed) + footers.len();
        gauge.peak.fetch_max(held, Ordering::Relaxed);
        Self {
            footers,
            gauge: Arc::clone(gauge),
        }
    }
}

impl Drop for HeldFooters {
    fn drop(&mut self) {
        self.gauge
            .held
            .fetch_sub(self.footers.len(), Ordering::Relaxed);
    }
}

#[derive(Default)]
struct FooterGauge {
    held: AtomicUsize,
    peak: AtomicUsize,
}

struct SharedDrive {
    loader: ParquetFileLoader,
    sink: ReplaySinkParts,
    schedule: ReplaySchedule,
    spill_root: PathBuf,
    gets: Arc<GetBudget>,
    footers_held: Arc<FooterGauge>,
    failure: DriveFailure,
    groups_completed: AtomicU64,
    groups_in_flight: AtomicU64,
    rows_emitted: AtomicU64,
    fallback_groups: AtomicU64,
    peak_unresolved: AtomicU64,
    spill_runs: AtomicU64,
    started: Instant,
    last_progress: Mutex<Instant>,
}

/// Pieces a group worker needs from the sink, without the sink's pivot.
struct ReplaySinkParts {
    aggregator: Arc<dyn crate::meta::aggregator::VariantMetaAggregator>,
    resolver: Arc<crate::meta::cohort_resolver::CohortResolver>,
    filter: crate::meta::sink::MinCohortFilter,
    regression_types: crate::meta::regression_allowlist::RegressionAllowlist,
    min_cohort_mcc: u32,
    admission: crate::meta::contribution::CohortAdmission,
    repo: Arc<dyn crate::results_repo::ResultsRepository<MetaResult>>,
    /// Concrete repo, when production built the sink. Tests that inject a
    /// trait object skip the partition-complete hook; finalize still compacts.
    staging: Option<Arc<StagingResultsRepository<MetaResult>>>,
}

/// Walk groups with at most `schedule.groups_in_flight` resident windows.
///
/// Spill runs go under a directory this drive creates in `spill_root` and
/// removes when it returns, so drives sharing a root, replaying the same
/// chromosome and phenotype, never touch each other's runs. One worker and
/// one resident group is the serial value path: row values match a
/// full-group drain, and absent a spill, row order inside a partition follows
/// `(position, genetic_entity_id)`.
/// Variants at or below the greatest spilled position are written at group end.
pub(super) fn drive_scheduled(
    loader: ParquetFileLoader,
    partitions: Vec<PartitionEntry>,
    sink: &mut MetaSink,
    schedule: ReplaySchedule,
    spill_root: PathBuf,
) -> Result<DriveStats, Box<dyn Error>> {
    if partitions.is_empty() {
        return Ok(DriveStats {
            peak_gets: 0,
            fallback_groups: 0,
            rows_emitted: 0,
            peak_unresolved: 0,
            spill_runs: 0,
            peak_footers_held: 0,
        });
    }
    std::fs::create_dir_all(&spill_root)
        .map_err(|e| format!("create spill root '{}': {e}", spill_root.display()))?;
    let spill = tempfile::Builder::new()
        .prefix("meta-replay-spill-")
        .tempdir_in(&spill_root)
        .map_err(|e| format!("create spill dir in '{}': {e}", spill_root.display()))?;
    let file_count = partitions.len();
    let plans = group_plans(partitions);
    let staging = sink.staging_repo();
    let shared = Arc::new(SharedDrive {
        loader,
        sink: ReplaySinkParts {
            aggregator: sink.aggregator(),
            resolver: sink.resolver(),
            filter: sink.filter(),
            regression_types: sink.regression_types().clone(),
            min_cohort_mcc: sink.min_cohort_mcc(),
            admission: sink.cohort_admission(),
            repo: sink.repo(),
            staging,
        },
        schedule,
        spill_root: spill.path().to_path_buf(),
        gets: get_budget(schedule.inflight_gets),
        footers_held: Arc::default(),
        failure: DriveFailure::default(),
        groups_completed: AtomicU64::new(0),
        groups_in_flight: AtomicU64::new(0),
        rows_emitted: AtomicU64::new(0),
        fallback_groups: AtomicU64::new(0),
        peak_unresolved: AtomicU64::new(0),
        spill_runs: AtomicU64::new(0),
        started: Instant::now(),
        last_progress: Mutex::new(Instant::now()),
    });

    let mut counters = MetaCounters {
        regression_list_admits_none: shared
            .sink
            .regression_types
            .admits(&crate::entities::RegressionType::None),
        ..MetaCounters::default()
    };
    let job_count = plans.len();
    info!(
        "Replay phase: drive starting, groups={} files={} groups_in_flight={}",
        job_count, file_count, schedule.groups_in_flight
    );
    let resident = schedule.groups_in_flight.max(1);
    // Std threads, not a nested Rayon scope. The CLI installs a pool of
    // `--threads` workers and this function may already be running on one of
    // them. A scope that both sends jobs and waits for workers deadlocks
    // that pool when it has one thread, and stalls a larger pool once every
    // worker is inside the scope.
    let counter_slot = Arc::new(Mutex::new(MetaCounters::default()));
    let (tx, rx) = std::sync::mpsc::sync_channel::<GroupJob>(resident);
    let rx = Arc::new(Mutex::new(rx));
    let mut workers = Vec::with_capacity(resident);
    for _ in 0..resident {
        let rx = Arc::clone(&rx);
        let shared = Arc::clone(&shared);
        let counters = Arc::clone(&counter_slot);
        workers.push(std::thread::spawn(move || {
            worker_loop(rx, shared, &counters)
        }));
    }
    // The workers hold the only receivers. If every worker has panicked,
    // `send` must return `Err` instead of blocking on a live `Arc` that
    // nobody receives from. The join below then reports the panic.
    drop(rx);
    // Footers are read here, one group ahead of the bounded queue, so at
    // most `2 * resident + 1` groups hold footers: one being read, a full
    // queue, and one per worker.
    for plan in plans {
        if stop_requested(&shared) {
            shared.failure.note_cancel();
            break;
        }
        if tx.send(plan.read_footers(&shared)).is_err() {
            break;
        }
    }
    drop(tx);
    for worker in workers {
        if let Err(payload) = worker.join() {
            shared.failure.fail(err(format!(
                "meta replay group worker panicked: {}",
                panic_payload(&payload)
            )));
        }
    }

    counters.merge_from(
        &counter_slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
    );
    *sink.counters_mut() = counters;
    log_progress(&shared, job_count, true);

    if let Some(error) = shared.failure.error() {
        return Err(error);
    }
    if empiroar_core::cancel::is_cancelled() {
        return Err(Box::new(Cancelled));
    }
    Ok(DriveStats {
        peak_gets: shared.gets.peak_in_flight(),
        fallback_groups: shared.fallback_groups.load(Ordering::Relaxed) as usize,
        rows_emitted: shared.rows_emitted.load(Ordering::Relaxed),
        peak_unresolved: shared.peak_unresolved.load(Ordering::Relaxed) as usize,
        spill_runs: shared.spill_runs.load(Ordering::Relaxed),
        peak_footers_held: shared.footers_held.peak.load(Ordering::Relaxed),
    })
}

/// What one scheduled drive observed. `peak_gets` is the high-water of
/// concurrent reads, each holding one permit across one row-group open or
/// one batch read. `fallback_groups` is how many groups left the position
/// merge and re-read as a full group. `rows_emitted` counts rows of
/// committed groups only; a streaming pass a fallback replaced is not
/// included. `peak_unresolved` is the largest unresolved band of any group.
/// `spill_runs` counts runs written under the spill root.
#[derive(Debug, Clone, Copy)]
pub struct DriveStats {
    pub peak_gets: usize,
    pub fallback_groups: usize,
    pub rows_emitted: u64,
    pub peak_unresolved: usize,
    pub spill_runs: u64,
    /// Most file footers the drive held at once.
    pub(crate) peak_footers_held: usize,
}

fn worker_loop(
    rx: Arc<Mutex<std::sync::mpsc::Receiver<GroupJob>>>,
    shared: Arc<SharedDrive>,
    counters: &Mutex<MetaCounters>,
) {
    loop {
        let job = {
            let guard = match rx.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.recv()
        };
        let Ok(job) = job else {
            break;
        };
        if stop_requested(&shared) {
            shared.failure.note_cancel();
            // Drain the queue so the sender is not stuck, but do not run.
            continue;
        }
        shared.groups_in_flight.fetch_add(1, Ordering::Relaxed);
        let outcome = drive_one_group(&shared, &job);
        shared.groups_in_flight.fetch_sub(1, Ordering::Relaxed);
        match outcome {
            Ok(group_counters) => {
                match counters.lock() {
                    Ok(mut slot) => slot.merge_from(&group_counters),
                    Err(poisoned) => {
                        shared.failure.fail(err(format!(
                            "meta replay counter lock poisoned: {poisoned:?}"
                        )));
                        continue;
                    }
                }
                shared.groups_completed.fetch_add(1, Ordering::Relaxed);
                maybe_log(&shared);
            }
            Err(error) => {
                shared.failure.fail(error);
            }
        }
    }
}

/// Pool and store one group. A failure, a panic, or a stop caused by a
/// sibling's failure discards the rows the group already staged; on an
/// interrupt the discard is refused and staging rolls back with the run.
fn drive_one_group(
    shared: &Arc<SharedDrive>,
    job: &GroupJob,
) -> Result<MetaCounters, Box<dyn Error + Send + Sync>> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool_and_store_group(shared, job)
    }))
    .unwrap_or_else(|payload| {
        Err(err(format!(
            "meta replay group chrom={} phenotype_id={} panicked: {}",
            job.chrom,
            job.phenotype_id,
            panic_payload(&payload)
        )))
    })
    .map_err(|error| discard_failed_group(shared, job, error))
}

/// Streamed chunks are staged mid-group, and finalize publishes every staged
/// partition, so a failed group's rows would publish as a truncated file
/// that an append-skip-existing rerun then skips. A failed discard marks the
/// drive so the driver aborts instead of finalizing. It does not replace the
/// group's error: it is logged, and appended unless the group was
/// cancelled. A discard refused because the run is cancelled is neither
/// logged nor marked: the cancelled run's abort or finalize rolls staging
/// back.
fn discard_failed_group(
    shared: &SharedDrive,
    job: &GroupJob,
    error: Box<dyn Error + Send + Sync>,
) -> Box<dyn Error + Send + Sync> {
    let Err(discard_error) = discard_staged_partition(shared, job) else {
        return error;
    };
    if empiroar_core::cancel::is_cancelled_message(&discard_error.to_string()) {
        return error;
    }
    shared.failure.note_discard_failed(job);
    log::error!(
        "meta replay group chrom={} phenotype_id={} failed and its staged rows were not discarded: {discard_error}",
        job.chrom, job.phenotype_id
    );
    if error.downcast_ref::<Cancelled>().is_some() {
        return error;
    }
    err(format!(
        "{error}; discarding its staged rows also failed: {discard_error}"
    ))
}

/// Delete every batch this group staged. A sink without a staging
/// repository has nothing staged to delete.
fn discard_staged_partition(
    shared: &SharedDrive,
    job: &GroupJob,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let Some(staging) = shared.sink.staging.as_ref() else {
        return Ok(());
    };
    let key = meta_partition_key(job.phenotype_id.as_ref(), job.chrom.as_ref())
        .map_err(|e| err(e.to_string()))?;
    // A group that panicked inside the repository may have poisoned it.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        staging
            .discard_partition(&key)
            .map_err(|e| err(e.to_string()))
    }))
    .unwrap_or_else(|payload| Err(err(format!("panicked: {}", panic_payload(&payload)))))
}

fn pool_and_store_group(
    shared: &Arc<SharedDrive>,
    job: &GroupJob,
) -> Result<MetaCounters, Box<dyn Error + Send + Sync>> {
    let mut cohort_files: BTreeMap<u16, Vec<(&PartitionEntry, &CachedParquetFooter)>> =
        BTreeMap::new();
    for (entry, footer) in job.entries.iter().zip(&job.footers.footers) {
        let footer = discovered_footer(entry, footer)?;
        cohort_files
            .entry(entry.cohort_idx)
            .or_default()
            .push((entry, footer));
    }
    let spill_dir = shared.spill_root.join(format!(
        "meta-replay-spill/{}/{}",
        job.chrom, job.phenotype_id
    ));
    std::fs::create_dir_all(&spill_dir)
        .map_err(|e| err(format!("create spill dir '{}': {e}", spill_dir.display())))?;
    let _cleanup = SpillCleanup {
        path: spill_dir.clone(),
    };
    let mut window = ReplayWindow::new(
        Arc::clone(&shared.sink.aggregator),
        Arc::clone(&shared.sink.resolver),
        shared.sink.filter,
        shared.sink.regression_types.clone(),
        shared.sink.min_cohort_mcc,
        shared.sink.admission,
        shared.schedule.unresolved_cap,
        spill_dir.clone(),
    )
    .with_emit_chunk(shared.schedule.emit_chunk);
    // One cursor per cohort file. The first batch of every file in this
    // group is fetched together, under the GET budget, before the pivot
    // starts. `file_slot` is stable per file so two leaves of one cohort keep
    // independent cursors. Drained rows are stored as they leave the merge,
    // so absent a spill, a sorted group does not retain the chromosome.
    let mut prepared = Vec::new();
    let mut registered = Vec::new();
    for (cohort_idx, files) in &cohort_files {
        let sample_set = shared
            .sink
            .resolver
            .name_for_idx(*cohort_idx)
            .ok_or_else(|| err(format!("cohort index {cohort_idx} has no name")))?;
        let sample_set: Arc<str> = Arc::from(sample_set);
        for (file_slot, (entry, footer)) in files.iter().enumerate() {
            let file_slot = u32::try_from(file_slot).map_err(|_| {
                err(format!(
                    "cohort {cohort_idx} has more files than a u32 slot"
                ))
            })?;
            registered.push((*cohort_idx, file_slot));
            prepared.push(PreparedFile {
                cohort_idx: entry.cohort_idx,
                file_slot,
                path: entry.parquet_relative_path.clone(),
                sample_set: Arc::clone(&sample_set),
                footer: (*footer).clone(),
            });
        }
    }
    window
        .expect_cohort_files(registered)
        .map_err(|e| err(e.to_string()))?;
    if stop_requested(shared) {
        window.abort().ok();
        let _ = std::fs::remove_dir_all(&spill_dir);
        return Err(cancelled());
    }
    let mut cursors = open_cursors(shared, &prepared, &job.chrom, &job.phenotype_id)?;
    // One batch per feed, always to the open file with the smallest next
    // position. Files then advance together by position, not by batch
    // count, so a sparse cohort does not run ahead of a dense one and the
    // band stays about one batch per file. A finished file releases only
    // its own slot. The cohort stays open until every file of that cohort
    // has finished. A file that is not position-ordered re-reads from row
    // group 0 and replaces any rows this pass already stored.
    let mut open: Vec<usize> = (0..cursors.len()).collect();
    let mut streamed = StreamedRows::new(shared.schedule.emit_chunk);
    loop {
        let Some(slot) = (0..open.len()).min_by_key(|&slot| cursors[open[slot]].published) else {
            break;
        };
        let index = open[slot];
        if stop_requested(shared) {
            window.abort().ok();
            let _ = std::fs::remove_dir_all(&spill_dir);
            return Err(cancelled());
        }
        match cursors[index].feed_next(shared, &mut window)? {
            FeedStep::Fed(rows) => streamed.push(shared, rows)?,
            FeedStep::FileDone(rows) => {
                open.remove(slot);
                streamed.push(shared, rows)?;
            }
            FeedStep::Unsorted(reason) => {
                info!(
                    "meta replay group chrom={} phenotype_id={} falls back to a full-group drain: {reason}",
                    job.chrom, job.phenotype_id
                );
                break;
            }
        }
    }
    let kept = if window.fell_back() {
        drop(cursors);
        // Compaction merges with an existing final file. Do not compact the
        // partial streaming pass; the fallback replaces those staged batches.
        if streamed.stored > 0 {
            discard_streamed_partition(shared, job)?;
        }
        pool_group_from_start(
            shared,
            &mut window,
            &prepared,
            &job.chrom,
            &job.phenotype_id,
        )?
    } else {
        streamed.finish(shared)? + store_tail(shared, &mut window)?
    };
    let peak = window.peak_unresolved() as u64;
    shared.peak_unresolved.fetch_max(peak, Ordering::Relaxed);
    shared
        .spill_runs
        .fetch_add(u64::from(window.spill_runs()), Ordering::Relaxed);
    if window.fell_back() {
        shared.fallback_groups.fetch_add(1, Ordering::Relaxed);
    }
    // `ReplayWindow::emit_variant` already counted `n_meta_records` and the
    // heterogeneity fields. Do not add them again.
    let counters = window.counters().clone();
    drop(_cleanup);

    if let Some(staging) = shared.sink.staging.as_ref() {
        let key = meta_partition_key(job.phenotype_id.as_ref(), job.chrom.as_ref())
            .map_err(|e| err(e.to_string()))?;
        staging
            .on_partition_complete(&key)
            .map_err(|e| err(e.to_string()))?;
    }
    shared.rows_emitted.fetch_add(kept, Ordering::Relaxed);
    Ok(counters)
}

/// The re-read footer of `entry`, when it has the column presence discover
/// gated. The row plan is built from this footer, so a file rewritten after
/// discover would otherwise skip the headline refusal and the Firth SE
/// source discover recorded.
fn discovered_footer<'a>(
    entry: &PartitionEntry,
    footer: &'a Result<CachedParquetFooter, String>,
) -> Result<&'a CachedParquetFooter, Box<dyn Error + Send + Sync>> {
    let path = &entry.parquet_relative_path;
    let footer = footer.as_ref().map_err(|cause| {
        err(format!(
            "failed to read the parquet footer of '{path}': {cause}"
        ))
    })?;
    let columns = ColumnPresence::of(footer.arrow_schema());
    if columns != entry.columns {
        return Err(err(format!(
            "GWAS Parquet '{path}' changed after discover: discover saw headline columns {}, \
             the drive read {columns}",
            entry.columns
        )));
    }
    Ok(footer)
}

enum FeedStep {
    Fed(Vec<MetaResult>),
    FileDone(Vec<MetaResult>),
    /// The file left position order. The group re-reads from row group 0.
    Unsorted(String),
}

/// Store one drained batch. Returns how many rows were handed to the sink.
fn store_rows(
    shared: &SharedDrive,
    rows: &[MetaResult],
) -> Result<u64, Box<dyn Error + Send + Sync>> {
    if rows.is_empty() {
        return Ok(0);
    }
    shared
        .sink
        .repo
        .store_batch(rows)
        .map_err(|e| err(e.to_string()))?;
    Ok(rows.len() as u64)
}

/// Rows the streaming pass drained, stored one emit chunk at a time.
///
/// Each `store_batch` stages one parquet file per partition. A feed drains
/// about one read batch, so storing each drain on its own would stage
/// hundreds of small files per group.
struct StreamedRows {
    rows: Vec<MetaResult>,
    chunk: usize,
    stored: u64,
}

impl StreamedRows {
    fn new(chunk: usize) -> Self {
        Self {
            rows: Vec::new(),
            chunk: chunk.max(1),
            stored: 0,
        }
    }

    fn push(
        &mut self,
        shared: &SharedDrive,
        rows: Vec<MetaResult>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.rows.extend(rows);
        while self.rows.len() >= self.chunk {
            self.stored += store_rows(shared, &self.rows[..self.chunk])?;
            self.rows.drain(..self.chunk);
        }
        Ok(())
    }

    /// Store the partial chunk. Returns every row this pass stored.
    fn finish(self, shared: &SharedDrive) -> Result<u64, Box<dyn Error + Send + Sync>> {
        Ok(self.stored + store_rows(shared, &self.rows)?)
    }
}

/// Store every row the window still holds, one emit chunk per batch.
/// Returns how many rows were handed to the sink.
fn store_tail(
    shared: &SharedDrive,
    window: &mut ReplayWindow,
) -> Result<u64, Box<dyn Error + Send + Sync>> {
    let mut stored = 0;
    window.finish_group(|rows| store_rows(shared, rows).map(|n| stored += n))?;
    Ok(stored)
}

/// Drop staged batches from a streaming pass that is about to be replaced,
/// so compaction cannot merge the partial pass with the fallback. The final
/// object is not written yet: this group has not called
/// `on_partition_complete`, and finalize runs only after every group has
/// returned.
fn discard_streamed_partition(
    shared: &SharedDrive,
    job: &GroupJob,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    if shared.sink.staging.is_none() {
        return Err(err(
            "an unsorted replay group already stored rows, and the sink has no staging directory to replace them",
        ));
    }
    discard_staged_partition(shared, job)
}

/// One cohort file read one decoded batch at a time across its row groups.
///
/// Holds only the open row group's decoder. Empty batches and empty row
/// groups are skipped, so neither is mistaken for the end of the file.
struct FileBatches {
    reader: MetaRowGroupReader,
    stream: Option<MetaRowGroupStream<'static>>,
    next_row_group: usize,
}

impl FileBatches {
    /// Next non-empty batch of the open row group. `None` ends that group
    /// and drops its stream.
    fn next_in_group(
        &mut self,
        shared: &SharedDrive,
    ) -> Result<Option<MetaRowGroupBatch>, Box<dyn Error + Send + Sync>> {
        while let Some(stream) = self.stream.as_mut() {
            let batch = {
                let _permit = GetPermit::acquire(&shared.gets);
                stream.next_batch().map_err(|e| err(e.to_string()))?
            };
            match batch {
                Some(batch) if batch.batch.num_rows() > 0 => return Ok(Some(batch)),
                Some(_) => {}
                None => self.stream = None,
            }
        }
        Ok(None)
    }

    /// Index of the next row group the footer says has rows. Opens nothing.
    fn upcoming_row_group(&mut self) -> Option<usize> {
        while self.next_row_group < self.reader.row_group_count() {
            if self.reader.row_group_rows(self.next_row_group) > 0 {
                return Some(self.next_row_group);
            }
            self.next_row_group += 1;
        }
        None
    }

    /// The next row group's footer min, when no row group is open and the
    /// footer proves it. Opens nothing.
    fn upcoming_footer_min(&mut self) -> Option<u32> {
        if self.stream.is_some() {
            return None;
        }
        let index = self.upcoming_row_group()?;
        self.reader.row_group_min_position(index)
    }

    /// Next non-empty batch of the file, opening row groups in file order.
    /// `None` is the end of the file.
    fn next_batch(
        &mut self,
        shared: &SharedDrive,
    ) -> Result<Option<MetaRowGroupBatch>, Box<dyn Error + Send + Sync>> {
        loop {
            if let Some(batch) = self.next_in_group(shared)? {
                return Ok(Some(batch));
            }
            let Some(index) = self.upcoming_row_group() else {
                return Ok(None);
            };
            self.next_row_group += 1;
            let _permit = GetPermit::acquire(&shared.gets);
            if empiroar_core::cancel::is_cancelled() {
                return Err(cancelled());
            }
            self.stream = Some(
                self.reader
                    .open_row_group(
                        index,
                        &shared.loader,
                        shared.schedule.read_batch,
                        Some(&empiroar_core::cancel::is_cancelled),
                    )
                    .map_err(|e| err(e.to_string()))?,
            );
        }
    }
}

struct CohortCursor {
    cohort_idx: u16,
    file_slot: u32,
    file: FileBatches,
    sample_set: Arc<str>,
    chrom: Arc<str>,
    phenotype_id: Arc<str>,
    /// Decoded and not yet fed. Its min is the next position this file
    /// published, unless that came from the footer.
    ahead: Option<MetaRowGroupBatch>,
    /// Next position this file last published. `0` before its first feed,
    /// matching the window's opening hold.
    published: u32,
}

impl CohortCursor {
    fn open(
        shared: &SharedDrive,
        cohort_idx: u16,
        file_slot: u32,
        path: &str,
        sample_set: Arc<str>,
        chrom: Arc<str>,
        phenotype_id: Arc<str>,
        footer: &CachedParquetFooter,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let reader = open_meta_row_group_reader(path, footer).map_err(|e| err(e.to_string()))?;
        let mut file = FileBatches {
            reader,
            stream: None,
            next_row_group: 0,
        };
        let ahead = file.next_batch(shared)?;
        Ok(Self {
            cohort_idx,
            file_slot,
            file,
            sample_set,
            chrom,
            phenotype_id,
            ahead,
            published: 0,
        })
    }

    /// The next batch not yet fed or accepted.
    fn take_batch(
        &mut self,
        shared: &SharedDrive,
    ) -> Result<Option<MetaRowGroupBatch>, Box<dyn Error + Send + Sync>> {
        match self.ahead.take() {
            Some(batch) => Ok(Some(batch)),
            None => self.file.next_batch(shared),
        }
    }

    /// Feed one batch with the smallest position this file has not fed.
    ///
    /// Inside a row group that is the next batch's min, so that batch is
    /// decoded now and kept as the look-ahead. At a row-group end a footer
    /// min names it without opening the next group. `None` is the end of
    /// the file, which then releases its slot.
    fn feed_next(
        &mut self,
        shared: &SharedDrive,
        window: &mut ReplayWindow,
    ) -> Result<FeedStep, Box<dyn Error + Send + Sync>> {
        let Some(current) = self.take_batch(shared)? else {
            // An empty file never feeds. Release its opening hold here, or
            // the merge waits for a position that will not arrive.
            return Ok(FeedStep::FileDone(self.finish(window)?));
        };
        let next_position = self.next_position(shared)?;
        let mut emitted = match self.feed(window, &current, next_position) {
            Ok(rows) => rows,
            Err(ReplayWindowError::Unsorted(reason)) => {
                return Ok(FeedStep::Unsorted(format!(
                    "{}: {reason}",
                    self.file.reader.relative_path()
                )));
            }
            Err(error) => return Err(self.window_error(error)),
        };
        drop(current);
        match next_position {
            Some(position) => {
                self.published = position;
                Ok(FeedStep::Fed(emitted))
            }
            None => {
                // After the last batch: releasing first would drain a band
                // those rows have not joined. A file whose rows were all
                // rejected still holds the opening position until now.
                emitted.extend(self.finish(window)?);
                Ok(FeedStep::FileDone(emitted))
            }
        }
    }

    fn next_position(
        &mut self,
        shared: &SharedDrive,
    ) -> Result<Option<u32>, Box<dyn Error + Send + Sync>> {
        if self.ahead.is_none() {
            self.ahead = self.file.next_in_group(shared)?;
        }
        if self.ahead.is_none() {
            if let Some(min) = self.file.upcoming_footer_min() {
                return Ok(Some(min));
            }
            self.ahead = self.file.next_batch(shared)?;
        }
        match &self.ahead {
            Some(batch) => batch.min_position().map_err(|e| err(e.to_string())),
            None => Ok(None),
        }
    }

    fn feed(
        &self,
        window: &mut ReplayWindow,
        batch: &MetaRowGroupBatch,
        next_position: Option<u32>,
    ) -> Result<Vec<MetaResult>, ReplayWindowError> {
        let view = MetaArrowBatch::from_batch(&batch.batch, &batch.plan)
            .map_err(|e| ReplayWindowError::Fatal(e.to_string()))?;
        let rows = view
            .iter(&self.sample_set, &self.phenotype_id, &self.chrom)
            .map(|row| CohortContribution::new(self.cohort_idx, row));
        window.feed_batch(self.cohort_idx, self.file_slot, rows, next_position)
    }

    fn finish(
        &self,
        window: &mut ReplayWindow,
    ) -> Result<Vec<MetaResult>, Box<dyn Error + Send + Sync>> {
        window
            .file_finished(self.cohort_idx, self.file_slot)
            .map_err(|e| self.window_error(e))
    }

    /// Re-read rows enter the window without moving a cursor.
    fn accept(
        &self,
        window: &mut ReplayWindow,
        batch: &MetaRowGroupBatch,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let view = MetaArrowBatch::from_batch(&batch.batch, &batch.plan)
            .map_err(|e| err(e.to_string()))?;
        for row in view.iter(&self.sample_set, &self.phenotype_id, &self.chrom) {
            window
                .accept_retained(self.cohort_idx, &row)
                .map_err(|e| self.window_error(e))?;
        }
        Ok(())
    }

    fn window_error(&self, error: ReplayWindowError) -> Box<dyn Error + Send + Sync> {
        err(format!("{}: {error}", self.file.reader.relative_path()))
    }
}

/// One cohort file the group will open, with its footer.
struct PreparedFile {
    cohort_idx: u16,
    file_slot: u32,
    path: String,
    sample_set: Arc<str>,
    footer: CachedParquetFooter,
}

fn open_cursors(
    shared: &Arc<SharedDrive>,
    prepared: &[PreparedFile],
    chrom: &Arc<str>,
    phenotype_id: &Arc<str>,
) -> Result<Vec<CohortCursor>, Box<dyn Error + Send + Sync>> {
    if prepared.is_empty() {
        return Ok(Vec::new());
    }
    // Std threads, not a nested Rayon scope. This worker may already be a
    // pool thread, and a scope that waits for its own spawned opens
    // deadlocks a one-thread pool. The GET budget still caps the data reads.
    let n = prepared.len();
    let mut opened = Vec::with_capacity(n);
    for (ordinal, file) in prepared.iter().enumerate() {
        let shared = Arc::clone(shared);
        let chrom = Arc::clone(chrom);
        let phenotype_id = Arc::clone(phenotype_id);
        let cohort_idx = file.cohort_idx;
        let file_slot = file.file_slot;
        let path = file.path.clone();
        let sample_set = file.sample_set.clone();
        let footer = file.footer.clone();
        opened.push((
            ordinal,
            std::thread::spawn(move || {
                if stop_requested(&shared) {
                    return Err(cancelled());
                }
                CohortCursor::open(
                    &shared,
                    cohort_idx,
                    file_slot,
                    &path,
                    sample_set,
                    chrom,
                    phenotype_id,
                    &footer,
                )
            }),
        ));
    }
    let joined = opened.into_iter().map(|(ordinal, handle)| {
        handle
            .join()
            .map(|result| (ordinal, result))
            .map_err(|payload| (ordinal, payload))
    });
    fold_open_joins(joined)
}

/// Fold cursor-open joins in spawn order.
///
/// A join panic is that handle's own ordinal, not ordinal 0. The first
/// failure in join order wins: a later open error does not replace an
/// earlier panic, and a later panic does not replace an earlier open error.
/// Remaining handles are still joined. `Ok` cursors are dropped when any
/// failure was recorded.
fn fold_open_joins<I, T, E>(joins: I) -> Result<Vec<T>, Box<dyn Error + Send + Sync>>
where
    I: IntoIterator<Item = Result<(usize, Result<T, E>), (usize, Box<dyn std::any::Any + Send>)>>,
    E: std::fmt::Display,
{
    let mut slots: Vec<Option<T>> = Vec::new();
    let mut first_failure: Option<Box<dyn Error + Send + Sync>> = None;
    for joined in joins {
        match joined {
            Ok((ordinal, Ok(cursor))) => {
                if slots.len() <= ordinal {
                    slots.resize_with(ordinal + 1, || None);
                }
                slots[ordinal] = Some(cursor);
            }
            Ok((_, Err(error))) => {
                if first_failure.is_none() {
                    first_failure = Some(err(error.to_string()));
                }
            }
            Err((ordinal, payload)) => {
                if first_failure.is_none() {
                    first_failure = Some(err(format!(
                        "cohort open thread panicked at ordinal {ordinal}: {}",
                        panic_payload(&payload)
                    )));
                }
            }
        }
    }
    if let Some(error) = first_failure {
        drop(slots);
        return Err(error);
    }
    Ok(slots
        .into_iter()
        .map(|slot| slot.expect("cursor"))
        .collect())
}

/// Re-read every cohort file from row group 0, pool the group in one pass,
/// and store it. Returns how many rows were handed to the sink.
///
/// The streaming path already discarded its emissions. This second pass
/// pays for the row groups again, through the same batch reader. A leaf
/// whose later batch is behind an earlier batch's greatest position is a
/// caller: a leaf compaction appended to, or a concatenated file.
fn pool_group_from_start(
    shared: &Arc<SharedDrive>,
    window: &mut ReplayWindow,
    prepared: &[PreparedFile],
    chrom: &Arc<str>,
    phenotype_id: &Arc<str>,
) -> Result<u64, Box<dyn Error + Send + Sync>> {
    window
        .rebuffer_for_full_drain()
        .map_err(|e| err(e.to_string()))?;
    let mut cursors = open_cursors(shared, prepared, chrom, phenotype_id)?;
    for cursor in &mut cursors {
        // Spill after each accepted batch, so the retained band passes the
        // cap by at most one batch. `finish_group` merges the runs.
        while let Some(batch) = cursor.take_batch(shared.as_ref())? {
            if stop_requested(shared) {
                window.abort().ok();
                return Err(cancelled());
            }
            cursor.accept(window, &batch)?;
            spill_retained(window)?;
        }
        // Close the slot without emitting. `finish_group` is the only drain
        // of this pass. `file_finished` would emit the same variants again.
        window
            .mark_file_exhausted(cursor.cohort_idx, cursor.file_slot)
            .map_err(|e| err(e.to_string()))?;
    }
    store_tail(shared, window)
}

fn spill_retained(window: &mut ReplayWindow) -> Result<(), Box<dyn Error + Send + Sync>> {
    window.spill_if_over_cap().map_err(|e| err(e.to_string()))
}

/// Move each run of equal `(chrom, phenotype_id)` entries into one plan.
fn group_plans(partitions: Vec<PartitionEntry>) -> Vec<GroupPlan> {
    let mut plans: Vec<GroupPlan> = Vec::new();
    for entry in partitions {
        match plans.last_mut() {
            Some(plan) if plan.chrom == entry.chrom && plan.phenotype_id == entry.phenotype_id => {
                plan.entries.push(entry);
            }
            _ => plans.push(GroupPlan {
                chrom: Arc::clone(&entry.chrom),
                phenotype_id: Arc::clone(&entry.phenotype_id),
                entries: vec![entry],
            }),
        }
    }
    plans
}

struct SpillCleanup {
    path: PathBuf,
}

impl Drop for SpillCleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn stop_requested(shared: &SharedDrive) -> bool {
    shared.failure.stopped() || empiroar_core::cancel::is_cancelled()
}

fn panic_payload(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        return (*message).to_string();
    }
    if let Some(message) = payload.downcast_ref::<String>() {
        return message.clone();
    }
    "non-string panic payload".to_string()
}

fn err(message: impl Into<String>) -> Box<dyn Error + Send + Sync> {
    message.into().into()
}

fn cancelled() -> Box<dyn Error + Send + Sync> {
    Box::new(Cancelled)
}

/// The drive's first error and the flag every group polls to stop.
///
/// An error is recorded before `failed` is published, so a group that sees
/// `failed` and stops finds the error that stopped it already recorded.
#[derive(Default)]
struct DriveFailure {
    failed: AtomicBool,
    first_error: Mutex<Option<String>>,
    /// `chrom=… phenotype_id=…` of each group whose staged rows are still in
    /// staging. The first error may be another group's, and a cancelled
    /// group records no error, so the partition is named here.
    undiscarded: Mutex<Vec<String>>,
}

impl DriveFailure {
    /// A [`Cancelled`] is a cancel, not the run's first error. A lower layer
    /// that stringified one is recognised by its canonical message.
    fn fail(&self, error: Box<dyn Error + Send + Sync>) {
        let message = error.to_string();
        if error.downcast_ref::<Cancelled>().is_some()
            || empiroar_core::cancel::is_cancelled_message(&message)
        {
            self.note_cancel();
            return;
        }
        self.record(message);
        self.failed.store(true, Ordering::Release);
    }

    /// A group or the dispatcher stopped. `Cancelled` is recorded for a
    /// global cancel, or when no failure explains the stop; a sibling's
    /// failure has already recorded its own error.
    fn note_cancel(&self) {
        if empiroar_core::cancel::is_cancelled() || !self.stopped() {
            self.record(Cancelled.to_string());
        }
        self.failed.store(true, Ordering::Release);
    }

    /// `job` failed and its staged rows are still in staging.
    fn note_discard_failed(&self, job: &GroupJob) {
        self.undiscarded
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(format!(
                "chrom={} phenotype_id={}",
                job.chrom, job.phenotype_id
            ));
    }

    fn record(&self, message: String) {
        let mut slot = self
            .first_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.is_none() {
            *slot = Some(message);
        }
    }

    fn stopped(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    fn first_error(&self) -> Option<String> {
        self.first_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// The drive error. Typed [`UndiscardedStagedRows`] when a discard
    /// failed, so the driver aborts instead of finalizing.
    fn error(&self) -> Option<Box<dyn Error>> {
        let error = self.first_error()?;
        let partitions = self
            .undiscarded
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        Some(if partitions.is_empty() {
            error.into()
        } else {
            Box::new(UndiscardedStagedRows { error, partitions })
        })
    }
}

/// A drive error after which a failed group's staged rows could not be
/// deleted. Finalize would publish them as a truncated partition; the
/// driver aborts the sink instead. `error` is the drive's first error,
/// which may belong to another group than any of `partitions`.
#[derive(Debug)]
pub(crate) struct UndiscardedStagedRows {
    error: String,
    partitions: Vec<String>,
}

impl std::fmt::Display for UndiscardedStagedRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}; staged rows of {} could not be discarded; run aborted",
            self.error,
            self.partitions.join(", ")
        )
    }
}

impl Error for UndiscardedStagedRows {}

fn maybe_log(shared: &SharedDrive) {
    let Ok(mut last) = shared.last_progress.lock() else {
        return;
    };
    if last.elapsed() < PROGRESS_INTERVAL {
        return;
    }
    *last = Instant::now();
    drop(last);
    log_progress(shared, 0, false);
}

fn log_progress(shared: &SharedDrive, job_count: usize, force: bool) {
    if !force && shared.started.elapsed() < PROGRESS_INTERVAL {
        return;
    }
    info!(
        "meta replay: groups_completed={} groups_in_flight={} rows_emitted={} peak_unresolved={} planned_groups={} elapsed_s={}",
        shared.groups_completed.load(Ordering::Relaxed),
        shared.groups_in_flight.load(Ordering::Relaxed),
        shared.rows_emitted.load(Ordering::Relaxed),
        shared.peak_unresolved.load(Ordering::Relaxed),
        job_count,
        shared.started.elapsed().as_secs(),
    );
}

#[cfg(test)]
mod tests;
