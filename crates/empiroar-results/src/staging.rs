//! Staging Results Repository with Local Disk Staging and Partition Compaction
//!
//! Two-phase write strategy for partitioned results:
//! 1. Phase 1: Fast, non-blocking writes to local temp disk.
//! 2. Phase 2: Compact temp files into a single parquet per partition and
//!    write to final storage when partitions are complete.
//!
//! This reduces the number of output files from many small batches to one file
//! per partition, regardless of whether the final destination is GCS or local
//! disk. The engine is record-type agnostic via [`ArrowResultRecord`].

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

use log::{debug, error, info, warn};

use empiroar_core::cancel::Cancelled;
use empiroar_storage::StorageBackend;
use parquet::file::reader::{FileReader, SerializedFileReader};

use crate::compacted_file_name::CompactedFileName;
use crate::partition_config::PartitionConfig;
use crate::record::{ArrowResultRecord, ResultsRepository};

mod compacted_counts;
mod compaction;
mod compaction_coordinator;
mod finalize;
mod grouping;
mod journal;
mod lifecycle;
mod writer;

pub use finalize::StagingFinalizeProfile;

use compaction::{compact_partition, scan_staging_for_remaining_files, ORPHAN_RESCAN_LABEL};
use compaction_coordinator::{CompactionError, CompactionFn, PartitionCompactionCoordinator};
use finalize::RepositoryLifecycle;
use grouping::group_by_partition;
use journal::PublicationJournal;
use writer::{
    spawn_writer_pool, CancellationState, QueueReclamation, WriteRequest, WriterMessage, WriterPool,
};

/// How long a partition-ticket wait tolerates no ticket publishing, so a lost
/// writer cannot pin the caller.
const PARTITION_WAIT_BOUND: std::time::Duration = std::time::Duration::from_secs(120);

/// Request to compact a set of partitions.
#[derive(Debug, Clone)]
pub struct CompactionRequest {
    /// Label for the batch of partitions (e.g. the completed chromosome).
    /// Informational only: the coordinator schedules and dedupes by partition
    /// key, so this does not affect which partitions are compacted.
    pub chromosome: String,
    /// Partition keys to compact.
    pub partition_keys: Vec<String>,
}

/// Which partitions accept writes, and the writes each has in flight.
///
/// One lock, so a store cannot record a ticket between a publication's last
/// ticket check and its seal.
#[derive(Default)]
pub(in crate::staging) struct PartitionAdmission {
    /// Tickets `store_batch` assigned to each partition and that a ticket
    /// wait has not yet observed. Cleared for the key once that wait has
    /// seen every one of them publish or retire, so a later batch of the
    /// same key is the only set the next wait covers.
    pub(in crate::staging) tickets: HashMap<String, Vec<u64>>,
    /// Partitions `on_partition_complete` sealed. A store into one is
    /// refused, and the first compaction that starts after the seal commits
    /// the partition's journal entry.
    pub(in crate::staging) published: HashSet<String>,
}

/// Staging Results Repository.
///
/// Writes results to local temp disk first, then compacts and uploads to final
/// storage when partitions are complete.
pub struct StagingResultsRepository<T: ArrowResultRecord + Clone + Send + 'static> {
    /// Local staging directory (e.g., /tmp/empiroar/{run_id}/).
    pub(in crate::staging) staging_dir: PathBuf,
    /// Partition configuration.
    pub(in crate::staging) partition_config: PartitionConfig,
    /// Process ID for unique file naming.
    pub(in crate::staging) process_id: String,
    /// Track batch counts per partition (for knowing which partitions have data).
    pub(in crate::staging) partition_batch_counts: Arc<Mutex<HashMap<String, usize>>>,
    /// Track which partitions exist per chromosome.
    pub(in crate::staging) chromosome_partitions: Arc<Mutex<HashMap<String, HashSet<String>>>>,
    /// Shared write queue and the threads that drain it.
    ///
    /// [`Self::new`] starts one writer thread. [`Self::new_with_writer_pool`]
    /// starts `n` writers before the first `store_batch`; `n > 1` also starts
    /// the dispatcher that owns the shared receiver. Finalize, abort, and cancel
    /// all drain the pool through [`WriterPool::shutdown`], the same happens-after
    /// edge a single handle provides.
    pub(in crate::staging) writer_pool: WriterPool<T>,
    /// Coordinator that parallelizes per-partition compaction while enforcing
    /// the single-writer-per-partition invariant. Owns the worker pool and
    /// dedupe state machine; this struct only submits requests through it.
    pub(in crate::staging) compaction_coordinator: Mutex<Option<PartitionCompactionCoordinator>>,
    /// Track completed compactions for cleanup verification.
    pub(in crate::staging) completed_compactions: Arc<Mutex<HashSet<String>>>,
    /// Track failed compactions with error messages.
    pub(in crate::staging) failed_compactions: Arc<Mutex<HashMap<String, String>>>,
    /// Repository lifecycle, including terminal failures that must never be
    /// mistaken for an idempotent successful commit.
    pub(in crate::staging) lifecycle: Mutex<RepositoryLifecycle>,
    /// Wakes cancellation callers waiting for the current cleanup owner.
    pub(in crate::staging) lifecycle_changed: Condvar,
    /// Per-repository cancellation state shared by producers and background I/O.
    pub(in crate::staging) cancelled: Arc<CancellationState>,
    /// Tracks detached payload-only reclamation after operational threads stop.
    pub(in crate::staging) reclamation: Arc<QueueReclamation>,
    /// First `create_dir_all` or `write_batch_to_local` error from the writer
    /// thread, or its panic. Written only on that failure arm. A cancel is not
    /// recorded here: `finalize` still returns [`Cancelled`] on that path.
    pub(in crate::staging) writer_error: Arc<Mutex<Option<String>>>,
    /// Next accepted-write ticket. `store_batch` assigns one per staged file
    /// before the send and records it against that file's partition.
    /// `on_partition_complete` waits only for the tickets recorded for that
    /// partition, so a sibling still encoding cannot hold this partition's
    /// compaction. Published and retired tickets are recorded on
    /// [`StagingFinalizeProfile`].
    pub(in crate::staging) next_write_ticket: std::sync::atomic::AtomicU64,
    /// Outstanding tickets per partition and the partitions already
    /// published. Shared with the compaction closure, which reads whether a
    /// partition is published when its compaction starts.
    pub(in crate::staging) partition_admission: Arc<Mutex<PartitionAdmission>>,
    /// Whether `on_partition_complete` seals and commits the partition. Off
    /// unless [`Self::with_partition_commits`] turns it on, so a repository
    /// whose run must roll back as a whole cannot commit by accident.
    pub(in crate::staging) commits_partitions: bool,
    /// Durable before-images for every final path first modified by this run.
    pub(in crate::staging) publication_journal: Arc<PublicationJournal>,
    /// The leaf name compaction publishes inside each partition directory.
    ///
    /// Behind a shared mutex because the single constructor starts the
    /// compaction machinery before the leaf name is chosen: the fluent
    /// [`Self::with_compacted_file_name`] replaces it after construction,
    /// and each compaction reads the current value when it starts. Staging
    /// identity, the journal, and rollback are name-agnostic — they key on
    /// the final path this name renders into.
    pub(in crate::staging) compacted_file_name: Arc<Mutex<CompactedFileName>>,
    pub(in crate::staging) final_storage: Arc<dyn StorageBackend>,
    /// Per-step wall clock for the last [`Self::do_finalize`], plus the count of
    /// staged files written.
    ///
    /// Always on rather than feature-gated: this is six `Instant`s and one
    /// counter *per run* (not per row), so the cost is unmeasurable, and
    /// `finalize` is otherwise a single opaque number in every engine's run
    /// metadata. The staged-file count is the one number that makes staging write
    /// amplification visible -- compare it against rows written.
    pub(in crate::staging) finalize_profile: Arc<Mutex<StagingFinalizeProfile>>,
    /// Binds the record type across method boundaries; the engine itself is
    /// type-agnostic once records are materialized to Arrow batches.
    _record: PhantomData<T>,
}

impl<T: ArrowResultRecord + Clone + Send + 'static> StagingResultsRepository<T> {
    /// Create a new staging results repository that publishes each partition
    /// as `data.parquet`, the default leaf name.
    ///
    /// Every caller that does not name its output keeps this constructor and
    /// its behaviour unchanged. A caller that names each partition's leaf
    /// after its run configures it fluently with
    /// [`Self::with_compacted_file_name`]; there is no second constructor.
    ///
    /// # Arguments
    /// * `staging_dir` - Local directory for temporary staging.
    /// * `run_id` - Unique run identifier for staging subdirectory.
    /// * `final_output_dir` - Final output path (GCS or local).
    /// * `final_storage` - Storage backend for final output.
    /// * `partition_config` - Partition configuration, built from `T`'s own
    ///   declared table. This engine has no write-mode notion: it always
    ///   merge-compacts into the final output, so callers must enforce
    ///   write-mode semantics against the output root before constructing the
    ///   repository.
    /// * `num_compaction_workers` - Worker pool size for the per-partition
    ///   compaction coordinator. Production callers should size this to match
    ///   the analysis-wide thread count; zero is clamped to one so the
    ///   coordinator's invariants hold.
    pub fn new(
        staging_dir: &str,
        run_id: &str,
        final_output_dir: &str,
        final_storage: Arc<dyn StorageBackend>,
        partition_config: PartitionConfig,
        num_compaction_workers: usize,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Self::build(
            staging_dir,
            run_id,
            final_output_dir,
            final_storage,
            partition_config,
            num_compaction_workers,
            1,
        )
    }

    /// Create a repository with an explicit staging-writer pool.
    ///
    /// [`Self::new`] is this with `writer_pool_size = 1`, so every existing
    /// caller keeps one writer thread. Meta replay passes `min(4, threads)`
    /// as `writer_pool_size` and its compaction-worker count as
    /// `num_compaction_workers`. Zero on either pool is clamped to one. A
    /// size above one adds a dispatcher that owns the shared receiver.
    ///
    /// Staging file names are unchanged: `batch-{batch_num}-{process_id}.parquet`,
    /// published by `.tmp` rename. Orphan rescan still lists `*.parquet`.
    pub fn new_with_writer_pool(
        staging_dir: &str,
        run_id: &str,
        final_output_dir: &str,
        final_storage: Arc<dyn StorageBackend>,
        partition_config: PartitionConfig,
        num_compaction_workers: usize,
        writer_pool_size: usize,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Self::build(
            staging_dir,
            run_id,
            final_output_dir,
            final_storage,
            partition_config,
            num_compaction_workers,
            writer_pool_size,
        )
    }

    fn build(
        staging_dir: &str,
        run_id: &str,
        final_output_dir: &str,
        final_storage: Arc<dyn StorageBackend>,
        partition_config: PartitionConfig,
        num_compaction_workers: usize,
        writer_pool_size: usize,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        if !final_storage.supports_exact_file_removal() {
            return Err("staging results require a backend with exact file removal support".into());
        }
        let canonical = T::schema();
        // The config owns the schema this repository writes. It must be the
        // record type's canonical file schema, or an order-preserving subset
        // of it. A config built from another record type's table fails here
        // instead of producing a path that disagrees with the file.
        partition_config.check_file_schema_within(&canonical)?;
        let schema = Arc::clone(partition_config.file_schema());
        if schema.fields() != canonical.fields() && !T::SUPPORTS_COLUMN_SUBSET {
            return Err(format!(
                "partition config declares a column subset, but {} does not support one",
                std::any::type_name::<T>()
            )
            .into());
        }

        // Stage under `staging_dir/<run_id>/<process_id>/`. The extra
        // process-unique segment isolates concurrent repositories that share a
        // `run_id`: finalize recursively scans this repo's staging root and
        // compacts every parquet file it finds into this repo's final output,
        // so a shared staging root would let one repo's finalize absorb
        // another's staged rows. The per-process segment keeps each repo's
        // staged batches disjoint even under an id collision.
        let process_id = Self::generate_process_id();
        let staging_path = PathBuf::from(staging_dir).join(run_id).join(&process_id);
        fs::create_dir_all(&staging_path)?;

        debug!(
            "Staging results repository initialized: staging={}, final={}",
            staging_path.display(),
            final_output_dir
        );

        // Shared state
        let partition_batch_counts = Arc::new(Mutex::new(HashMap::new()));
        let chromosome_partitions = Arc::new(Mutex::new(HashMap::new()));
        let completed_compactions = Arc::new(Mutex::new(HashSet::new()));
        let failed_compactions = Arc::new(Mutex::new(HashMap::new()));
        let finalize_profile = Arc::new(Mutex::new(StagingFinalizeProfile::default()));
        let cancelled = Arc::new(CancellationState::default());
        let reclamation = Arc::new(QueueReclamation::default());
        let writer_error = Arc::new(Mutex::new(None));
        let publication_journal = Arc::new(PublicationJournal::new(&staging_path));
        let partition_admission = Arc::new(Mutex::new(PartitionAdmission::default()));
        let compacted_file_name = Arc::new(Mutex::new(CompactedFileName::DataParquet));

        // One queue, `writer_pool_size` threads. `new` passes 1.
        let writer_pool = spawn_writer_pool(
            writer_pool_size,
            staging_path.clone(),
            schema.clone(),
            finalize_profile.clone(),
            cancelled.clone(),
            reclamation.clone(),
            writer_error.clone(),
        );

        // Build the per-partition compaction closure. Each invocation runs the
        // canonical `compact_partition` merge/write path so the coordinator
        // stays single-purpose (scheduling and dedupe only); the merge logic
        // lives in exactly one place for SOLID single-source-of-truth reasons.
        let staging_dir_for_fn = staging_path.clone();
        let final_output_dir_for_fn = final_output_dir.to_string();
        let final_storage_for_fn = final_storage.clone();
        let compaction_cancelled = cancelled.clone();
        let compaction_journal = publication_journal.clone();
        let compaction_schema = Arc::clone(&schema);
        let compaction_file_name = Arc::clone(&compacted_file_name);
        let compaction_admission = Arc::clone(&partition_admission);
        let compaction_fn: CompactionFn = Arc::new(move |partition_key: &str| {
            // Read before listing staged files: a seal happens only after
            // every accepted write of the partition has landed, so a
            // compaction that starts sealed merges all of them.
            let published = compaction_admission
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .published
                .contains(partition_key);
            let staging_partition_dir = staging_dir_for_fn.join(partition_key);
            if !staging_partition_dir.exists() {
                debug!("Skipping non-existent partition: {}", partition_key);
                return Ok(());
            }
            // The leaf name is read when the compaction starts, so the
            // fluent with_compacted_file_name configuration (called after
            // this closure was built) is the name this compaction uses.
            let file_name = compaction_file_name
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            match compact_partition::<T>(
                &staging_partition_dir,
                partition_key,
                &final_output_dir_for_fn,
                &final_storage_for_fn,
                &compaction_cancelled,
                &compaction_journal,
                &compaction_schema,
                &file_name,
            ) {
                Ok(()) => {
                    if published {
                        let final_path = file_name.path(&final_output_dir_for_fn, partition_key);
                        match compaction_journal.commit(&final_path) {
                            Ok(true) => debug!("Committed published partition {partition_key}"),
                            Ok(false) => {}
                            Err(error) => warn!(
                                "Partition {partition_key} is published but not committed, so a cancel rolls it back: {error}"
                            ),
                        }
                    }
                    Ok(())
                }
                Err(error) if error.downcast_ref::<Cancelled>().is_some() => {
                    Err(CompactionError::Cancelled)
                }
                Err(error) => Err(CompactionError::Failed(error.to_string())),
            }
        });

        let compaction_coordinator = PartitionCompactionCoordinator::new_with_cancellation(
            num_compaction_workers,
            completed_compactions.clone(),
            failed_compactions.clone(),
            compaction_fn,
            cancelled.clone(),
            reclamation.clone(),
        );

        Ok(Self {
            staging_dir: staging_path,
            partition_config,
            process_id,
            partition_batch_counts,
            chromosome_partitions,
            writer_pool,
            compaction_coordinator: Mutex::new(Some(compaction_coordinator)),
            completed_compactions,
            failed_compactions,
            lifecycle: Mutex::new(RepositoryLifecycle::Live),
            lifecycle_changed: Condvar::new(),
            cancelled,
            reclamation,
            writer_error,
            next_write_ticket: std::sync::atomic::AtomicU64::new(1),
            partition_admission,
            commits_partitions: false,
            publication_journal,
            compacted_file_name,
            final_storage,
            finalize_profile,
            _record: PhantomData,
        })
    }

    /// Configure the leaf name compaction publishes inside each partition
    /// directory, and return the repository for further chaining:
    /// `StagingResultsRepository::new(...)?.with_compacted_file_name(name)`.
    ///
    /// This is the one knob that chooses a leaf other than the default
    /// `data.parquet` — the repository keeps a single constructor, so the
    /// naming decision is a fluent configuration instead of a second
    /// constructor. The engine merge-compacts only this target leaf
    /// (merging it with itself on re-compaction) and never reads,
    /// rewrites, or deletes other leaves in the same partition, so runs
    /// publishing different leaf names coexist within a partition.
    ///
    /// The staging id passed to [`Self::new`] stays independent of the
    /// published name: name each run's leaf after its session run id with
    /// [`CompactedFileName::first_run_part`], while staging isolation keeps
    /// using the constructor's own ids. Call this before the first write —
    /// the name is read when each partition compacts, so configuring after
    /// finalize only affects compactions that have not run yet.
    ///
    /// # Arguments
    /// * `file_name` - The leaf each partition is published as.
    pub fn with_compacted_file_name(self, file_name: CompactedFileName) -> Self {
        // No `mut self`: the name lives behind a shared mutex, so the
        // configuration is an interior write, not a field move.
        *self
            .compacted_file_name
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = file_name;
        self
    }

    /// Make [`ResultsRepository::on_partition_complete`] publish: seal the partition and
    /// commit it once compacted, so a later cancel or abort keeps it, and
    /// return the repository for further chaining. Call it before the first
    /// write. A run whose partitions must roll back together, such as a
    /// meta-analysis, does not call it.
    pub fn with_partition_commits(mut self) -> Self {
        self.commits_partitions = true;
        self
    }

    /// Generate a unique process ID for file naming.
    fn generate_process_id() -> String {
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let random_value = rand::random::<u32>();
        format!("{}-{:x}", timestamp, random_value)
    }

    /// Trigger compaction for all partitions of a chromosome.
    ///
    /// Finalize's caller for the partitions no publication compacted. The
    /// underlying coordinator dedupes overlapping submissions for the same
    /// partition and parallelizes compaction across disjoint partitions.
    fn trigger_compaction_for_chromosome(&self, chromosome: &str) -> Result<(), Box<dyn Error>> {
        let partition_keys = {
            let chr_partitions = self.chromosome_partitions.lock().unwrap();
            chr_partitions
                .get(chromosome)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .collect::<Vec<_>>()
        };

        if partition_keys.is_empty() {
            debug!("No partitions to compact for chromosome {}", chromosome);
            return Ok(());
        }

        debug!(
            "Triggering compaction for chromosome {} ({} partitions)",
            chromosome,
            partition_keys.len()
        );

        self.submit_compaction_request(CompactionRequest {
            chromosome: chromosome.to_string(),
            partition_keys,
        })
    }

    /// Delete every staged batch of `partition_key`, so a replacement pass
    /// stages the partition from scratch.
    ///
    /// Waits for that partition's accepted writes first. The partition must
    /// not have been compacted, and no caller may store into it until this
    /// returns. Batch numbering, the chromosome index, and the staged-file
    /// profile afterwards count only batches staged after this call.
    pub fn discard_partition(&self, partition_key: &str) -> Result<(), Box<dyn Error>> {
        drop(self.settle_partition_tickets(partition_key, PARTITION_WAIT_BOUND)?);
        let (files, rows) = remove_staged_batches(&self.staging_dir.join(partition_key))?;
        self.partition_batch_counts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(partition_key);
        self.chromosome_partitions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .retain(|_, keys| {
                keys.remove(partition_key);
                !keys.is_empty()
            });
        let mut profile = self
            .finalize_profile
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        profile.staged_files_written = profile.staged_files_written.saturating_sub(files);
        profile.staged_rows_written = profile.staged_rows_written.saturating_sub(rows);
        Ok(())
    }

    fn lock_admission(&self) -> std::sync::MutexGuard<'_, PartitionAdmission> {
        self.partition_admission
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Take a write ticket for `partition_key` and record it, unless the
    /// partition is already published.
    fn admit_write(&self, partition_key: &str) -> Result<u64, Box<dyn Error>> {
        let mut admission = self.lock_admission();
        if admission.published.contains(partition_key) {
            return Err(format!(
                "internal error: partition {partition_key} was already published, and a published partition accepts no more rows"
            )
            .into());
        }
        let ticket = self
            .next_write_ticket
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        admission
            .tickets
            .entry(partition_key.to_string())
            .or_default()
            .push(ticket);
        Ok(ticket)
    }

    /// Block until every ticket recorded for `partition_key` has published or
    /// been retired, then drop that set so a later batch of the same key is
    /// waited on by itself. Returns the admission lock taken when the set
    /// was dropped, so the caller can seal the partition before any store
    /// records a new ticket.
    ///
    /// An empty set means this partition has no accepted write still in
    /// flight. A ticket recorded while waiting is waited on too. A writer
    /// error recorded while waiting is returned instead of compacting an
    /// incomplete partition. `bound` is a no-progress timeout: it restarts
    /// whenever any ticket publishes or retires, so this partition may queue
    /// behind other partitions' encodes for longer. The error names this
    /// partition's own outstanding tickets.
    ///
    /// The error is read again after the tickets clear: a dispatcher that
    /// drops a write records the error and then retires the ticket, and both
    /// can land between the first read and the ticket check.
    fn settle_partition_tickets(
        &self,
        partition_key: &str,
        bound: std::time::Duration,
    ) -> Result<std::sync::MutexGuard<'_, PartitionAdmission>, Box<dyn Error>> {
        let recorded_error = || {
            self.writer_error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        };
        let mut settled = 0;
        let mut deadline = std::time::Instant::now() + bound;
        loop {
            if self.cancelled.is_cancelled() {
                return Err(Box::new(Cancelled));
            }
            if let Some(error) = recorded_error() {
                return Err(error.into());
            }
            let tickets = self
                .lock_admission()
                .tickets
                .get(partition_key)
                .cloned()
                .unwrap_or_default();
            let (closed, now_settled) = {
                let profile = self
                    .finalize_profile
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                (
                    profile.published_tickets(&tickets),
                    profile.settled_ticket_count(),
                )
            };
            if closed {
                if let Some(error) = recorded_error() {
                    return Err(error.into());
                }
                let mut admission = self.lock_admission();
                let unchanged = admission
                    .tickets
                    .get(partition_key)
                    .map_or(tickets.is_empty(), |current| *current == tickets);
                if unchanged {
                    admission.tickets.remove(partition_key);
                    return Ok(admission);
                }
            }
            if now_settled > settled {
                settled = now_settled;
                deadline = std::time::Instant::now() + bound;
            }
            if std::time::Instant::now() >= deadline {
                let still_open = tickets
                    .iter()
                    .map(|ticket| ticket.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                return Err(format!(
                    "staging writer did not publish accepted writes [{still_open}] for partition {partition_key} before the wait elapsed"
                )
                .into());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Submit a request directly to the coordinator. Returns Err if the
    /// coordinator has already been shut down (post-finalize).
    fn submit_compaction_request(&self, request: CompactionRequest) -> Result<(), Box<dyn Error>> {
        if self.cancelled.is_cancelled() {
            return Err(Box::new(Cancelled));
        }
        let coord_guard = self.compaction_coordinator.lock().unwrap();
        match coord_guard.as_ref() {
            Some(coord) => coord
                .submit(request)
                .map_err(|e| Box::<dyn Error>::from(e.to_string())),
            None => {
                warn!("Compaction coordinator already shut down");
                Ok(())
            }
        }
    }

    /// Block until all currently-submitted compaction work has drained.
    ///
    /// Useful for tests and for any caller that needs to know compaction is
    /// quiescent without finalizing the repository.
    pub fn wait_for_compactions(&self) {
        if let Some(coord) = self.compaction_coordinator.lock().unwrap().as_ref() {
            coord.wait_idle();
        }
    }

    /// Trigger compaction for any chromosomes that haven't been compacted yet.
    ///
    /// Called during finalization to ensure all data is moved to final output.
    /// Logs one outcome per repository, tagged with its staging directory:
    /// nothing staged, all compacted, or the chromosomes it triggers.
    fn trigger_pending_compactions(&self) {
        let staging = self.staging_dir.display();
        let chromosomes: Vec<String> = {
            let chr_partitions = self.chromosome_partitions.lock().unwrap();
            chr_partitions.keys().cloned().collect()
        };

        if chromosomes.is_empty() {
            debug!("Pending compactions in {staging}: none staged");
            return;
        }

        let completed = self.completed_compactions.lock().unwrap();
        let pending: Vec<String> = chromosomes
            .into_iter()
            .filter(|chr| {
                let chr_partitions = self.chromosome_partitions.lock().unwrap();
                if let Some(partitions) = chr_partitions.get(chr) {
                    partitions.iter().any(|p| !completed.contains(p))
                } else {
                    false
                }
            })
            .collect();
        drop(completed);

        if pending.is_empty() {
            debug!("Pending compactions in {staging}: all compacted");
            return;
        }

        debug!(
            "Pending compactions in {staging}: triggering {} chromosome(s) {pending:?}",
            pending.len()
        );
        for chromosome in pending {
            if self.cancelled.is_cancelled() {
                break;
            }
            if let Err(e) = self.trigger_compaction_for_chromosome(&chromosome) {
                warn!(
                    "Failed to trigger pending compaction for chromosome {}: {}",
                    chromosome, e
                );
            }
        }
    }

    /// Scan staging directory for any remaining files and trigger re-compaction.
    ///
    /// Handles the race where compaction runs before all writes complete: files
    /// written after the initial `read_dir` are re-submitted here so they are
    /// not lost during cleanup.
    fn trigger_final_compaction_for_remaining_files(&self) {
        if self.cancelled.is_cancelled() {
            return;
        }
        let remaining_partitions = match scan_staging_for_remaining_files(&self.staging_dir) {
            Ok(partitions) => partitions,
            Err(e) => {
                warn!(
                    "Failed to scan staging directory for remaining files: {}",
                    e
                );
                return;
            }
        };

        if remaining_partitions.is_empty() {
            debug!("No remaining files in staging directory");
            return;
        }

        info!(
            "Found {} partitions with remaining files after initial compaction - triggering final compaction",
            remaining_partitions.len()
        );

        // Route every remaining partition through a single compaction request
        // keyed by full partition path. The coordinator dedupes by partition
        // key and parallelizes across disjoint partitions, so the orphan path
        // needs no domain-specific chromosome bucketing. `chromosome` on the
        // request is a request-label only; it does not affect scheduling or
        // dedupe.
        let partition_count = remaining_partitions.len();
        if let Err(e) = self.submit_compaction_request(CompactionRequest {
            chromosome: ORPHAN_RESCAN_LABEL.to_string(),
            partition_keys: remaining_partitions,
        }) {
            warn!("Failed to send final compaction request: {}", e);
        } else {
            info!(
                "Triggered final compaction for {} partitions with remaining files",
                partition_count
            );
        }
    }

    fn do_finalize(&self) -> Result<(), Box<dyn Error>> {
        {
            let mut lifecycle = self.lifecycle.lock().unwrap();
            match &*lifecycle {
                RepositoryLifecycle::Live => *lifecycle = RepositoryLifecycle::Finalizing,
                RepositoryLifecycle::Committed => return Ok(()),
                RepositoryLifecycle::Cancelled => return Err(Box::new(Cancelled)),
                RepositoryLifecycle::Aborted => {
                    return Err("staging repository was aborted and was not committed".into());
                }
                RepositoryLifecycle::Finalizing => {
                    return Err("staging repository finalization is already in progress".into());
                }
                RepositoryLifecycle::Failed(error) | RepositoryLifecycle::RollbackFailed(error) => {
                    return Err(error.clone().into());
                }
            }
        }

        let result = self.finalize_live();
        let mut lifecycle = self.lifecycle.lock().unwrap();
        if matches!(*lifecycle, RepositoryLifecycle::Finalizing) {
            *lifecycle = match &result {
                Ok(()) => RepositoryLifecycle::Committed,
                Err(error) if error.downcast_ref::<Cancelled>().is_some() => {
                    RepositoryLifecycle::Cancelled
                }
                Err(error) => {
                    let message = error.to_string();
                    if Self::is_rollback_failure(&message) {
                        RepositoryLifecycle::RollbackFailed(message)
                    } else {
                        RepositoryLifecycle::Failed(message)
                    }
                }
            };
            self.lifecycle_changed.notify_all();
        }
        result
    }

    fn finalize_live(&self) -> Result<(), Box<dyn Error>> {
        info!("Finalizing staging repository - waiting for pending operations...");

        // Each step is timed into `finalize_profile` so a long "write" phase can
        // be attributed to the step that actually cost the time. Six `Instant`s
        // per run is free relative to the work they bracket.
        let finalize_start = std::time::Instant::now();

        // Steps 1-2: close the write channel and join the writer so every
        // staged file is complete on disk before compaction reads it.
        let writer_join_seconds = self.shutdown_writer()?;
        if self.cancelled.is_cancelled() {
            return self.finish_cancelled_finalize();
        }
        if let Some(error) = self.writer_error.lock().unwrap().clone() {
            return Err(error.into());
        }

        // Step 3: Trigger compaction for any chromosomes not yet compacted.
        let pending_start = std::time::Instant::now();
        self.trigger_pending_compactions();
        let pending_compaction_seconds = pending_start.elapsed().as_secs_f64();
        if self.cancelled.is_cancelled() {
            return self.finish_cancelled_finalize();
        }

        // Drain in-flight work before scanning for orphans so the orphan rescan
        // observes the post-compaction filesystem state.
        let wait_start = std::time::Instant::now();
        self.wait_for_compactions();
        let wait_for_compactions_seconds = wait_start.elapsed().as_secs_f64();
        if let Some(error) = self.compaction_failure() {
            self.shutdown_coordinator();
            if self.cancelled.is_cancelled() {
                return self.finish_cancelled_finalize();
            }
            return Err(error.into());
        }
        if self.cancelled.is_cancelled() {
            return self.finish_cancelled_finalize();
        }

        // Step 4: Final compaction pass to catch any files missed due to races.
        let final_compaction_start = std::time::Instant::now();
        self.trigger_final_compaction_for_remaining_files();
        let final_compaction_seconds = final_compaction_start.elapsed().as_secs_f64();
        if self.cancelled.is_cancelled() {
            return self.finish_cancelled_finalize();
        }

        // Step 5: Shut down the coordinator (waits for in-flight work then joins workers).
        let coordinator_shutdown_seconds = self.shutdown_coordinator();
        if self.cancelled.is_cancelled() {
            return self.finish_cancelled_finalize();
        }
        {
            // Recorded before the data-loss guard below, which can return early:
            // a failed finalize is exactly when the step breakdown matters most.
            let mut profile = self.finalize_profile.lock().unwrap();
            profile.writer_join_seconds = writer_join_seconds;
            profile.pending_compaction_seconds = pending_compaction_seconds;
            profile.wait_for_compactions_seconds = wait_for_compactions_seconds;
            profile.final_compaction_seconds = final_compaction_seconds;
            profile.coordinator_shutdown_seconds = coordinator_shutdown_seconds;
            profile.total_seconds = finalize_start.elapsed().as_secs_f64();
            debug!(
                "staging finalize: writer_join={:.3}s pending_compaction={:.3}s \
                 wait_compactions={:.3}s final_compaction={:.3}s shutdown={:.3}s \
                 staged_files={} staged_rows={} rows_per_file={:.2}",
                writer_join_seconds,
                pending_compaction_seconds,
                wait_for_compactions_seconds,
                final_compaction_seconds,
                coordinator_shutdown_seconds,
                profile.staged_files_written,
                profile.staged_rows_written,
                profile.mean_rows_per_staged_file(),
            );
        }

        // Step 6: If any compaction failed, do NOT delete staging (data loss guard).
        let failed = self.failed_compactions.lock().unwrap();
        if !failed.is_empty() {
            if self.cancelled.is_cancelled() {
                drop(failed);
                return self.finish_cancelled_finalize();
            }
            let failed_count = failed.len();
            let failed_partitions: Vec<String> = failed
                .iter()
                .map(|(k, v)| format!("{}: {}", k, v))
                .collect();

            error!(
                "Compaction failed for {} partition(s). Staging files preserved at {:?}",
                failed_count, self.staging_dir
            );
            for failure in &failed_partitions {
                error!("  - {}", failure);
            }

            return Err(format!(
                "Compaction failed for {} partition(s). Staging files preserved at {:?}. First failure: {}",
                failed_count,
                self.staging_dir,
                failed_partitions.first().unwrap_or(&"unknown".to_string())
            ).into());
        }
        drop(failed);

        // Verify all known partitions were compacted before cleanup.
        if self.cancelled.is_cancelled() {
            return self.finish_cancelled_finalize();
        }
        let remaining = match scan_staging_for_remaining_files(&self.staging_dir) {
            Ok(partitions) => partitions,
            Err(e) => {
                warn!("Failed to scan staging directory for verification: {}", e);
                Vec::new()
            }
        };
        if self.cancelled.is_cancelled() {
            return self.finish_cancelled_finalize();
        }

        if !remaining.is_empty() {
            error!(
                "Found {} partition(s) with uncompacted files. Staging files preserved at {:?}",
                remaining.len(),
                self.staging_dir
            );
            for partition in &remaining {
                error!("  - {}", partition);
            }

            return Err(format!(
                "Found {} partition(s) with uncompacted staging files. Data would be lost if cleaned up. \
                Staging files preserved at {:?}. Partitions: {:?}",
                remaining.len(),
                self.staging_dir,
                remaining
            ).into());
        }

        // Clean up staging now that all writes and compactions are complete.
        // Timed separately: unlinking one file per staged row is itself a cost
        // when a batch fans out into many single-row files.
        let cleanup_start = std::time::Instant::now();
        if self.cancelled.is_cancelled() {
            return self.finish_cancelled_finalize();
        }
        // This is the publication commit point. The cancellation check above is
        // the last one: after rollback data is discarded, finalize must report
        // success so its result remains consistent with the retained outputs.
        if let Err(error) = self.publication_journal.discard() {
            return Err(format!("failed to discard publication journal: {}", error).into());
        }
        if let Err(e) = self.cleanup_staging() {
            warn!("Failed to clean up staging directory: {}", e);
        }
        {
            let mut profile = self.finalize_profile.lock().unwrap();
            profile.cleanup_seconds = cleanup_start.elapsed().as_secs_f64();
            profile.total_seconds = finalize_start.elapsed().as_secs_f64();
        }

        debug!("Staging repository finalized - all operations complete");
        Ok(())
    }

    fn is_rollback_failure(message: &str) -> bool {
        message.contains("rollback failed") || message.contains("rollback failure")
    }

    fn finish_cancelled_finalize(&self) -> Result<(), Box<dyn Error>> {
        self.stop_background_work();
        self.rollback_cancelled_run()
            .map_err(|error| -> Box<dyn Error> { error })?;
        if let Err(error) = self.cleanup_after_rollback() {
            warn!("Failed to clean staging after cancellation: {}", error);
        }
        Err(Box::new(Cancelled))
    }

    fn rollback_cancelled_run(&self) -> Result<(), Box<dyn Error + Send + Sync>> {
        let compaction_failure = self.compaction_failure();
        let rollback_failure = self
            .publication_journal
            .rollback_all(&self.final_storage)
            .err()
            .map(|error| error.to_string());
        if compaction_failure.is_none() && rollback_failure.is_none() {
            return Ok(());
        }
        let mut failures = Vec::new();
        if let Some(error) = compaction_failure {
            failures.push(error);
        }
        if let Some(error) = rollback_failure {
            failures.push(error);
        }
        Err(failures.join("; ").into())
    }

    fn compaction_failure(&self) -> Option<String> {
        let failed = self.failed_compactions.lock().unwrap();
        if failed.is_empty() {
            return None;
        }
        let first = failed.iter().next();
        Some(match first {
            Some((partition, error)) => format!(
                "Compaction failed for {} partition(s). Staging files preserved at {:?}. First failure: {}: {}",
                failed.len(),
                self.staging_dir,
                partition,
                error
            ),
            None => unreachable!(),
        })
    }

    /// Per-step finalize cost and staged-file accounting for this repository.
    ///
    /// Meaningful only after [`ResultsRepository::finalize`]; the step durations
    /// are zero before it runs, while the staged-file counters accumulate live.
    pub fn finalize_profile(&self) -> StagingFinalizeProfile {
        self.finalize_profile
            .lock()
            .expect("staging finalize profile poisoned")
            .clone()
    }

    /// Get the staging directory path.
    pub fn staging_dir(&self) -> &Path {
        &self.staging_dir
    }

    #[cfg(test)]
    pub(in crate::staging) fn partition_value_from_key(key: &str, column: &str) -> Option<String> {
        compacted_counts::partition_value_from_key(key, column)
    }
}

/// Remove every staged `*.parquet` in one partition directory. Returns how
/// many files and rows were removed. A missing directory removes nothing.
fn remove_staged_batches(dir: &Path) -> Result<(u64, u64), Box<dyn Error>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok((0, 0)),
        Err(error) => return Err(format!("list staged batches {}: {error}", dir.display()).into()),
    };
    let (mut files, mut rows) = (0u64, 0u64);
    for entry in entries {
        let path = entry?.path();
        if path.extension().is_none_or(|ext| ext != "parquet") {
            continue;
        }
        rows += SerializedFileReader::new(fs::File::open(&path)?)?
            .metadata()
            .file_metadata()
            .num_rows() as u64;
        fs::remove_file(&path)
            .map_err(|error| format!("remove staged batch {}: {error}", path.display()))?;
        files += 1;
    }
    Ok((files, rows))
}

impl<T: ArrowResultRecord + Clone + Send + 'static> ResultsRepository<T>
    for StagingResultsRepository<T>
{
    #[cfg_attr(
        feature = "otel",
        tracing::instrument(
            skip_all,
            fields(batch_rows = results.len()),
            name = "staging_results_repo.store_batch"
        )
    )]
    fn store_batch(&self, results: &[T]) -> Result<(), Box<dyn Error>> {
        if self.cancelled.is_cancelled() {
            return Err(Box::new(Cancelled));
        }
        if results.is_empty() {
            return Ok(());
        }

        let groups = group_by_partition(&self.partition_config, results)?;

        for (partition_key, partition_results) in groups {
            let ticket = self.admit_write(&partition_key)?;

            // Track chromosome -> partition mapping for later compaction. The
            // chromosome is pulled from the record's own partition_value so the
            // engine stays record-type-agnostic. Records without a chromosome
            // dimension simply skip this tracking; finalize's orphan rescan
            // still compacts their partitions.
            if let Some(first_result) = partition_results.first() {
                if let Some(chromosome) =
                    first_result.partition_value(empiroar_storage::partition_columns::CHROM)
                {
                    let mut chr_partitions = self.chromosome_partitions.lock().unwrap();
                    chr_partitions
                        .entry(chromosome.to_string())
                        .or_default()
                        .insert(partition_key.clone());
                }
            }

            let batch_num = {
                let mut counts = self.partition_batch_counts.lock().unwrap();
                let count = counts.entry(partition_key.clone()).or_insert(0);
                let num = *count;
                *count += 1;
                num
            };

            let staging_path = self.staging_dir.join(&partition_key).join(format!(
                "batch-{:08}-{}.parquet",
                batch_num, self.process_id
            ));

            // Send to the writer pool. The pool lock covers the send only;
            // encode happens on a pool thread. Ownership of the rows moves
            // with the message.
            let sent = if self.cancelled.is_cancelled() {
                Err(Box::new(Cancelled) as Box<dyn Error>)
            } else {
                self.writer_pool.send(WriterMessage::Write(WriteRequest {
                    staging_path,
                    results: partition_results,
                    ticket,
                }))
            };
            if let Err(error) = sent {
                // The ticket was taken before the send. A failed send never
                // publishes, and a later `on_partition_complete` for this
                // same key would wait the full bound for a hole that will
                // not close. Drop it from this partition's list, and retire
                // it. The file was not written.
                {
                    let mut admission = self.lock_admission();
                    if let Some(recorded) = admission.tickets.get_mut(&partition_key) {
                        recorded.retain(|recorded_ticket| *recorded_ticket != ticket);
                        if recorded.is_empty() {
                            admission.tickets.remove(&partition_key);
                        }
                    }
                }
                self.finalize_profile
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .note_retired(ticket);
                return Err(error);
            }
        }

        Ok(())
    }

    /// Compact one partition whose rows have all been stored.
    ///
    /// Waits until every ticket `store_batch` recorded for `partition_key`
    /// has published or been retired. A sibling partition's ticket is not in
    /// that set, so an encode still running for another key cannot hold this
    /// compaction. The writer pool renames `.tmp` to `.parquet` after encode,
    /// and compaction lists `*.parquet`; this call does not submit while one
    /// of this partition's own files is still a `.tmp`.
    ///
    /// With [`Self::with_partition_commits`], this also publishes the
    /// partition: it is sealed under the same lock that clears its tickets,
    /// so a later [`ResultsRepository::store_batch`] into it is refused, and
    /// once a compaction that started after the seal succeeds its journal
    /// entry is committed, so a later cancel or abort leaves it published.
    /// Without it, the partition rolls back with the run like any other.
    ///
    /// Calling it again for a key resubmits a compaction and does nothing
    /// else. A second submit for the same key while the first is running
    /// sets the coordinator's pending-rerun bit and does not start a second
    /// writer for the final object. The chromosome label is informational,
    /// matching [`CompactionRequest`].
    fn on_partition_complete(&self, partition_key: &str) -> Result<(), Box<dyn Error>> {
        let mut admission = self.settle_partition_tickets(partition_key, PARTITION_WAIT_BOUND)?;
        if self.commits_partitions {
            admission.published.insert(partition_key.to_string());
        }
        drop(admission);
        self.submit_compaction_request(CompactionRequest {
            chromosome: partition_key.to_string(),
            partition_keys: vec![partition_key.to_string()],
        })
    }

    fn seals_partitions(&self) -> bool {
        self.commits_partitions
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        self.do_finalize()
    }

    fn abort(&self) -> Result<(), Box<dyn Error>> {
        self.abort_run().map_err(|e| e as Box<dyn Error>)
    }
}

#[cfg(test)]
#[path = "staging/tests.rs"]
mod tests;
