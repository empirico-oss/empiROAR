//! The write path: the pairwise stage's two staged tables, batched per outcome
//! partition.
//!
//! # The rule this module exists to hold
//!
//! **Batch per partition, not per parallel axis.** The runner's parallel axis is
//! the exposure; both tables partition on `outcome_id`. Those axes are
//! orthogonal, so rows accumulated the obvious way — as one exposure task produces
//! them — span every outcome partition at once, and
//! [`StagingResultsRepository`] splits such a batch back apart into one file per
//! row.
//!
//! pheno-assoc measured that exact failure at **82,330 staged files for 82,330
//! rows, ~580 MB written to produce 8.6 MB**, because a one-row parquet file of a
//! wide schema is almost pure footer. Its fix is
//! [`empiroar_results::merge_by_partition`], and this module uses it rather than
//! re-deriving it: an exposure task returns
//! [`empiroar_results::PartitionRows`] keyed by *outcome position*,
//! and the runner merges a write group's tasks into one `store_batch` per outcome.
//!
//! The staged-file count is therefore `n_outcomes x n_write_groups` per table, not
//! `n_pairs`. Dropping `exposure_id` from the per-instrument table's partition key
//! makes the *final* directory count O(K) as well; without both measures one of the
//! two counts is still quadratic. See
//! `mr_instrument::PARTITION_COLUMNS`.
//!
//! # Why two repositories and not one
//!
//! The two tables have different schemas and land under different roots, and
//! [`StagingResultsRepository`] is generic over exactly one record type. Sharing one
//! would mean erasing the record type, which is what the `ArrowResultRecord` seam
//! exists to avoid. What is shared is this struct: one place that knows both must be
//! finalized, and that a failure in either aborts the other rather than leaving half
//! of a run's output looking complete.
//!
//! # Why the network table is not here, though the crate writes one
//!
//! This sink opens only the pairwise tables. Opening
//! [`CAUSAL_NETWORK`](tables::CAUSAL_NETWORK) as well, which the pairwise stage has
//! no method that can write, would cost two things, and the second is the sharp one.
//!
//! It would pay for a table it could not use: [`StagingResultsRepository::new`] creates a
//! staging directory, spawns a background writer thread, and stands up a compaction
//! pool, so every pairwise run carried all three for a repository that received zero
//! rows.
//!
//! And it would claim the table root in the **write-mode preflight**, which is where the
//! real defect lies. The preflight refuses any table root that already exists under
//! [`WriteMode::ErrorIfExists`], so a sink covering every table meant the *stages
//! blocked each other*: a network stage sharing the run's output root — the
//! arrangement [`CausalRunConfig`](super::CausalRunConfig)'s `annotations` documentation
//! recommends, since it is what makes the sidecars joinable — would be refused
//! because stage one had written `mr_results`, and stage one would be refused
//! because stage two had written `causal_network`. Two stages of one pipeline could
//! only coexist under `Overwrite` or an append mode, which is a weaker guarantee
//! than either stage needs and silences the check on the tables it *should* be
//! guarding.
//!
//! So the preflight covers [`tables::PAIRWISE`] — what this stage writes, and
//! nothing else. A network stage opens its own repository over its own table and
//! gets the same guarantee independently.
//!
//! # Run-named leaves
//!
//! Both tables publish `<run_id>-part-001.parquet`: the leaf is named after
//! the MR session run id the metadata sidecar records, so a partition can hold
//! one leaf per run and a reader can join leaves to sidecars without opening
//! either. Both tables share the one id because they are one run's two views
//! of the same pairs; the staging id already was that id and its
//! staging-directory semantics are untouched — the leaf name is derived
//! beside it, not from it.
//!
//! The naming is a reader convenience, not an append licence. A run-named
//! leaf merge-compacts only its own target and never reads its siblings, so
//! a writer that appended beside a disagreeing sibling would publish cleanly
//! and leave a partition no reader could load whole — which is why this
//! stage admits no append mode at all ([`admit_write_mode`]):
//! `ErrorIfExists` refuses the occupied root, and `Overwrite` deletes the
//! planned partitions before publishing, so a partition never holds another
//! run's leaf beside this one's.

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use empiroar_results::{
    CompactedFileName, PartitionConfig, PartitionRows, ResultsRepository, StagingFinalizeProfile,
    StagingResultsRepository,
};
use empiroar_storage::{create_storage_backend, partition_columns, WriteMode, WriteModeSupport};

use crate::error::CausalError;
use crate::results::mr_instrument::mr_instruments_partitioned_schema;
use crate::results::mr_result::mr_results_partitioned_schema;
use crate::results::{MrInstrumentRow, MrResult};

/// Upper bound on compaction worker threads, mirroring the GWAS and pheno-assoc
/// caps. Beyond a handful of workers per-partition compaction is IO-bound and more
/// threads only add contention (and, on object stores, QPS pressure).
const MAX_COMPACTION_WORKERS: usize = 16;

/// Rows one write group may hold before the exposure axis is split.
///
/// The budget bounds `exposures_in_group x n_outcomes x rows_per_pair`, which is
/// what two-phase staging holds in memory between fitting a group and writing it.
///
/// Sized against the larger of the two tables, which is the per-instrument one:
/// at the single-chromosome scale that matters here, clumped instruments per trait
/// is 5-50, so one pair contributes tens of instrument rows against one estimate
/// row per method. ~2M rows is a few hundred MB of `MrInstrumentRow` including its
/// heap strings — comfortably above every shape a screened run produces, and low
/// enough that an unscreened 15,000-trait run degrades into more write groups
/// instead of exhausting memory.
const WRITE_GROUP_ROW_BUDGET: usize = 2_000_000;

/// Where each table's rows land, relative to the run's output root.
///
/// Subdirectories rather than one mixed root: the crate's tables have different
/// schemas, and a reader pointed at a root holding several would have to
/// discriminate by file content. Named after the tables themselves so a path is
/// self-describing.
pub mod tables {
    pub const MR_RESULTS: &str = "mr_results";
    pub const MR_INSTRUMENTS: &str = "mr_instruments";
    /// Written by the network stage, not by this one. Named here so both stages take
    /// the path from one place rather than each spelling the directory.
    pub const CAUSAL_NETWORK: &str = "causal_network";

    /// What the pairwise stage writes, for its write-mode preflight.
    ///
    /// Per stage rather than per crate: see the module docs for what a crate-wide list
    /// did to two stages sharing an output root.
    pub const PAIRWISE: &[&str] = &[MR_RESULTS, MR_INSTRUMENTS];
}

/// One write group's rows, grouped by outcome position so each table stages one
/// batch per outcome.
///
/// The two per-pair tables travel together because they are produced together: a
/// pair that yields estimate rows yields instrument rows in the same step, and
/// splitting them into two accumulators would let one be flushed without the other.
#[derive(Debug)]
pub struct PairRows {
    pub estimates: PartitionRows<MrResult>,
    pub instruments: PartitionRows<MrInstrumentRow>,
}

impl PairRows {
    /// Empty buckets for a group covering `n_outcomes` outcomes.
    ///
    /// `pairs_per_task` pre-sizes each bucket. It is the number of exposures the
    /// task holds rather than the number of outcomes, because a bucket collects one
    /// outcome's rows across the task's exposures.
    pub fn with_capacity(n_outcomes: usize, pairs_per_task: usize) -> Self {
        PairRows {
            estimates: PartitionRows::with_capacity(n_outcomes, pairs_per_task),
            instruments: PartitionRows::with_capacity(n_outcomes, pairs_per_task),
        }
    }

    pub fn n_estimates(&self) -> usize {
        self.estimates.len()
    }

    pub fn n_instruments(&self) -> usize {
        self.instruments.len()
    }
}

/// Row counts a finished run reports, and the staged-file counts behind them.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WriteTallies {
    pub estimate_rows: usize,
    pub instrument_rows: usize,
    /// Staged files across both tables, read from the repositories after
    /// `finalize`.
    ///
    /// The one number that makes write amplification visible: compare it against
    /// the row counts above. A run staging one file per row is the pheno-assoc bug
    /// reappearing, and this is where it would show.
    pub staged_files: usize,
}

/// The pairwise stage's two result tables, staged and compacted together.
pub(crate) struct PairwiseResultSink {
    estimates: StagingResultsRepository<MrResult>,
    instruments: StagingResultsRepository<MrInstrumentRow>,
}

/// Hand-written because [`StagingResultsRepository`] is not `Debug` — it owns a
/// channel, a writer thread, and a compaction pool, none of which have a useful
/// rendering. What a reader of a failed assertion wants is which tables the sink
/// covers and how much it has staged, which is what this prints.
impl std::fmt::Debug for PairwiseResultSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PairwiseResultSink")
            .field("tables", &tables::PAIRWISE)
            .field("staged_files", &self.staged_files())
            .finish()
    }
}

impl PairwiseResultSink {
    /// Build a sink under `output_root`, honouring the admitted `write_mode`
    /// ([`admit_write_mode`]) against each table that already exists.
    ///
    /// `run_id` is the MR session run id: it already scoped each table's staging
    /// directory, and it also names the leaf each table publishes
    /// (`<run_id>-part-001.parquet`), so the filename and the metadata sidecar
    /// record the same id. The staging identity itself is unchanged.
    ///
    /// The write mode is enforced here rather than delegated, because
    /// [`StagingResultsRepository`] has no write-mode notion — it always
    /// merge-compacts into its final output. Enforced against each of *this stage's*
    /// table roots, and *before* any repository is constructed, so a rejected run
    /// leaves no staging directory behind.
    ///
    /// Remote table roots consume the process's accepted storage policy
    /// (`empiroar_storage::configure_storage_policy`). `num_threads` stays
    /// the *compaction* budget — clamped to [`MAX_COMPACTION_WORKERS`] for
    /// the staging repositories' per-partition fan-out, deliberately not a
    /// storage-runtime policy.
    pub fn new(
        output_root: &str,
        staging_dir: Option<&str>,
        run_id: &str,
        write_mode: WriteMode,
        outcome_ids: &[Arc<str>],
        num_threads: usize,
    ) -> Result<Self, CausalError> {
        let workers = num_threads.clamp(1, MAX_COMPACTION_WORKERS);
        let root = output_root.trim_end_matches('/');

        for table in tables::PAIRWISE {
            enforce_write_mode(&format!("{root}/{table}"), write_mode, outcome_ids)?;
        }

        let staging_root = match staging_dir {
            Some(dir) => PathBuf::from(dir),
            None => std::env::temp_dir().join("empiroar-causal"),
        };
        let staging = staging_root.to_string_lossy().to_string();

        Ok(PairwiseResultSink {
            estimates: build_repo(&staging, run_id, root, tables::MR_RESULTS, workers, || {
                PartitionConfig::new(mr_results_partitioned_schema())
            })?,
            instruments: build_repo(
                &staging,
                run_id,
                root,
                tables::MR_INSTRUMENTS,
                workers,
                || PartitionConfig::new(mr_instruments_partitioned_schema()),
            )?,
        })
    }

    /// Stage one write group: merge its tasks' rows per outcome, then one
    /// `store_batch` per outcome per table.
    ///
    /// `n_outcomes` is the width the tasks' [`PartitionRows`] were built for, so it
    /// is the whole outcome axis rather than the group's exposure count.
    ///
    /// Returns the rows staged, so the caller tallies what was written rather than
    /// what it thought it produced.
    pub fn stage_group(
        &self,
        groups: Vec<PairRows>,
        n_outcomes: usize,
    ) -> Result<(usize, usize), CausalError> {
        let mut estimate_groups = Vec::with_capacity(groups.len());
        let mut instrument_groups = Vec::with_capacity(groups.len());
        for group in groups {
            estimate_groups.push(group.estimates);
            instrument_groups.push(group.instruments);
        }

        let staged_estimates =
            stage_by_partition(&self.estimates, estimate_groups, n_outcomes, "mr_results")?;
        let staged_instruments = stage_by_partition(
            &self.instruments,
            instrument_groups,
            n_outcomes,
            "mr_instruments",
        )?;
        Ok((staged_estimates, staged_instruments))
    }

    /// Compact both tables' staged batches into one file per partition.
    ///
    /// Both are finalized even if the first fails, and the first error is returned.
    /// Stopping at the first failure would leave the other table's staging directory
    /// and background writer thread behind, which is a leak on the path where
    /// something has already gone wrong.
    pub fn finalize(&self) -> Result<StagingFinalizeProfile, CausalError> {
        let outcomes = [self.estimates.finalize(), self.instruments.finalize()];
        let mut first_error: Option<Box<dyn Error>> = None;
        for outcome in outcomes {
            if let Err(err) = outcome {
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
        }
        if let Some(err) = first_error {
            return Err(CausalError::Output(format!(
                "finalizing causal results: {err}"
            )));
        }
        Ok(self.merged_finalize_profile())
    }

    /// Abort both staged tables without publishing partial results.
    pub fn abort(&self) -> Result<(), CausalError> {
        let outcomes = [self.estimates.abort(), self.instruments.abort()];
        let mut first_error = None;
        for outcome in outcomes {
            if let Err(err) = outcome {
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
        }
        if let Some(err) = first_error {
            return Err(CausalError::Output(format!(
                "aborting causal results: {err}"
            )));
        }
        Ok(())
    }

    /// Staged-file counts summed across both tables.
    ///
    /// Only the staged-file count is summed. The per-step wall clocks are not
    /// additive across two repositories finalized in sequence — they would read as a
    /// timeline and be a sum of two — so the profile this returns carries the counts
    /// and the *first* table's step timings, which is the one whose staging
    /// dominates.
    fn merged_finalize_profile(&self) -> StagingFinalizeProfile {
        let mut merged = self.estimates.finalize_profile();
        merged.staged_files_written += self.instruments.finalize_profile().staged_files_written;
        merged
    }

    /// Total staged files across both tables, for [`WriteTallies`].
    pub fn staged_files(&self) -> usize {
        let total = self.estimates.finalize_profile().staged_files_written
            + self.instruments.finalize_profile().staged_files_written;
        total as usize
    }
}

/// Exposures per write group, given the outcome axis and the row budget.
///
/// Delegates to [`empiroar_results::items_per_write_group`] with this module's
/// budget. Named here so the runner reads the intent rather than the arithmetic, and
/// so the budget has exactly one caller.
pub fn exposures_per_write_group(n_exposures: usize, n_outcomes: usize) -> usize {
    // Divided by the outcome axis alone rather than by `n_outcomes x rows_per_pair`,
    // because rows-per-pair is not known until the methods have run. The budget is
    // therefore a bound on *pairs* held rather than on rows, which is the
    // conservative direction: a pair yields at least one row.
    empiroar_results::items_per_write_group(n_exposures, n_outcomes, WRITE_GROUP_ROW_BUDGET)
}

fn stage_by_partition<T>(
    repo: &StagingResultsRepository<T>,
    groups: Vec<PartitionRows<T>>,
    n_outcomes: usize,
    table: &str,
) -> Result<usize, CausalError>
where
    T: empiroar_results::ArrowResultRecord + Clone + Send + 'static,
{
    let mut staged = 0;
    for (_, rows) in empiroar_results::merge_by_partition(groups, n_outcomes) {
        repo.store_batch(&rows)
            .map_err(|err| CausalError::Output(format!("staging {table}: {err}")))?;
        staged += rows.len();
    }
    Ok(staged)
}

fn build_repo<T, F>(
    staging: &str,
    run_id: &str,
    root: &str,
    table: &str,
    compaction_workers: usize,
    partition_config: F,
) -> Result<StagingResultsRepository<T>, CausalError>
where
    T: empiroar_results::ArrowResultRecord + Clone + Send + 'static,
    F: FnOnce() -> Result<PartitionConfig, empiroar_results::InvalidPartitionColumns>,
{
    let final_dir = format!("{root}/{table}");
    // A remote table root consumes the accepted storage policy.
    let storage = create_storage_backend(&final_dir)
        .map_err(|err| CausalError::Output(format!("{table} storage backend: {err}")))?;
    let config = partition_config()
        .map_err(|err| CausalError::Output(format!("{table} partition config: {err}")))?;
    // Staged under `<staging>/<run_id>/<pid>/` by the repository itself; the table
    // name is appended here so the three repositories of one run do not share a
    // staging root. They must not: `finalize` recursively compacts every parquet
    // file under its own staging root into its own final output, so a shared root
    // would let one table's finalize absorb another table's rows — three schemas
    // into one writer.
    let table_staging = format!("{}/{table}", staging.trim_end_matches('/'));
    // The published leaf is named after the MR session run id, for both
    // tables: the id the metadata sidecar records is the id the filename
    // shows, so a partition can hold one leaf per run and a reader can
    // join leaves to sidecars without opening either. The staging identity
    // above is untouched — the same id already scoped the staging
    // directory; the leaf name is derived beside it rather than
    // repurposing it.
    let file_name = CompactedFileName::first_run_part(run_id)
        .map_err(|err| CausalError::Output(format!("{table} run part file name: {err}")))?;
    Ok(StagingResultsRepository::new(
        &table_staging,
        run_id,
        &final_dir,
        storage,
        config,
        compaction_workers,
    )
    .map_err(|err| CausalError::Output(format!("{table} staging repository: {err}")))?
    .with_compacted_file_name(file_name))
}

/// Admit `write_mode` for the pairwise tables before a session, inputs, or
/// output exists. Does no I/O.
///
/// MR has no skip implementation, so accepting append-skip-existing would merge
/// this run's rows into another run's partitions.
pub(crate) fn admit_write_mode(write_mode: WriteMode) -> Result<WriteMode, CausalError> {
    Ok(WriteModeSupport {
        overwrite: true,
        append_skip_existing: false,
    }
    .admit((), write_mode, "experimental mr", "the pairwise MR tables")?
    .mode())
}

/// Enforce the admitted `write_mode` against one table root that may already
/// exist.
///
/// `Overwrite` deletes the outcome partitions this run will write; any other
/// mode refuses an existing root. Mirrors pheno-assoc's `build_staging_repo`,
/// which enforces at the same point and for the same reason.
///
/// A remote table root consumes the accepted storage policy; the clamped
/// compaction count is deliberately not forwarded here, because this
/// preflight's backend creation is remote I/O, not compaction.
fn enforce_write_mode(
    final_dir: &str,
    write_mode: WriteMode,
    outcome_ids: &[Arc<str>],
) -> Result<(), CausalError> {
    let storage = create_storage_backend(final_dir)
        .map_err(|err| CausalError::Output(format!("{final_dir} storage backend: {err}")))?;
    let exists = storage
        .exists(final_dir)
        .map_err(|err| CausalError::Output(format!("{final_dir}: {err}")))?;
    if !exists {
        return Ok(());
    }
    if write_mode != WriteMode::Overwrite {
        return Err(CausalError::Output(format!(
            "output path '{final_dir}' already exists (use overwrite)"
        )));
    }
    replace_planned_outcome_partitions(final_dir, storage.as_ref(), outcome_ids)
}

/// Delete each `outcome_id=` directory this run will write. The table root
/// stays, so an outcome absent from `outcome_ids` is not removed.
fn replace_planned_outcome_partitions(
    final_dir: &str,
    storage: &dyn empiroar_storage::StorageBackend,
    outcome_ids: &[Arc<str>],
) -> Result<(), CausalError> {
    let root = final_dir.trim_end_matches('/');
    for outcome_id in outcome_ids {
        let segment = empiroar_storage::partition_encoding::build_partition_segment(
            partition_columns::OUTCOME_ID,
            outcome_id,
        )
        .map_err(|err| CausalError::Output(format!("invalid outcome id '{outcome_id}': {err}")))?;
        let dir = format!("{root}/{segment}");
        storage.remove_dir_all(&dir).map_err(|err| {
            CausalError::Output(format!(
                "failed to replace outcome partition '{dir}': {err}"
            ))
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tempfile::tempdir;

    fn estimate_row(outcome: &str, exposure: &str) -> MrResult {
        use crate::results::{MrDiagnosticColumns, MrFitScope};
        let scope = MrFitScope {
            outcome_id: Arc::from(outcome),
            analysis_type: Arc::from("mr_ivw_fe"),
            environments: crate::results::FitEnvironments::single_dataset(),
        };
        MrResult {
            outcome_id: scope.outcome_id.clone(),
            exposure_id: Arc::from(exposure),
            method_id: Arc::from("ivw_fe"),
            analysis_type: scope.analysis_type.clone(),
            n_exposures: 1,
            environment_ids: String::new(),
            n_environments: 1,
            beta: Some(0.5),
            standard_error: Some(0.1),
            z: Some(5.0),
            p_value: Some(1e-6),
            ci_low: Some(0.3),
            ci_high: Some(0.7),
            n_instruments_supplied: 3,
            n_instruments_used: 3,
            diagnostics: MrDiagnosticColumns::default(),
            error_kind: None,
            error_details: None,
        }
    }

    /// The stage's table list is what its preflight covers, so it must name exactly
    /// the tables this sink opens — and must not name the one it cannot write.
    #[test]
    fn the_pairwise_table_list_is_the_two_tables_this_sink_writes() {
        assert_eq!(
            tables::PAIRWISE,
            [tables::MR_RESULTS, tables::MR_INSTRUMENTS]
        );
        assert!(
            !tables::PAIRWISE.contains(&tables::CAUSAL_NETWORK),
            "the pairwise stage has no method that can write the network table, so \
             claiming its root would block the stage that can"
        );
    }

    /// A single write group covering the whole exposure axis is the default shape:
    /// the budget only splits when the pair count would exceed it.
    #[test]
    fn a_run_within_budget_is_one_write_group() {
        assert_eq!(exposures_per_write_group(100, 100), 100);
        assert_eq!(exposures_per_write_group(1_000, 1_000), 1_000);
        // The unscreened target shape splits rather than holding 2.25e8 pairs.
        let per_group = exposures_per_write_group(15_000, 15_000);
        assert_eq!(per_group, 133);
        assert!(per_group * 15_000 <= WRITE_GROUP_ROW_BUDGET);
    }

    /// The property the whole module is for, asserted on real parquet: rows spanning
    /// many outcomes across many tasks stage one file per *outcome*, not one per row.
    #[test]
    fn rows_spanning_outcomes_stage_one_file_per_outcome_not_one_per_row() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("out").to_string_lossy().to_string();
        let staging = dir.path().join("staging").to_string_lossy().to_string();
        let sink =
            PairwiseResultSink::new(&root, Some(&staging), "run1", WriteMode::Overwrite, &[], 2)
                .expect("sink");

        const OUTCOMES: usize = 4;
        const TASKS: usize = 3;
        let groups: Vec<PairRows> = (0..TASKS)
            .map(|task| {
                let mut rows = PairRows::with_capacity(OUTCOMES, 1);
                for outcome in 0..OUTCOMES {
                    rows.estimates.push(
                        outcome,
                        estimate_row(&format!("outcome{outcome}"), &format!("exposure{task}")),
                    );
                }
                rows
            })
            .collect();

        let (estimates, instruments) = sink.stage_group(groups, OUTCOMES).expect("staged");
        assert_eq!(estimates, TASKS * OUTCOMES, "every row was staged");
        assert_eq!(instruments, 0);

        sink.finalize().expect("finalized");

        // 12 rows across 4 partitions: 4 staged files, not 12. The staging repository
        // is what would have split a cross-partition batch into one file per row, so
        // this number is the regression test for the amplification class of bug.
        assert_eq!(
            sink.staged_files(),
            OUTCOMES,
            "one staged file per outcome partition"
        );

        let written: Vec<PathBuf> = walk_parquet(std::path::Path::new(&root));
        assert_eq!(
            written.len(),
            OUTCOMES,
            "one compacted file per outcome directory, got {written:?}"
        );
    }

    #[test]
    fn abort_discards_staged_pairwise_rows_without_promotion() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("out").to_string_lossy().to_string();
        let staging = dir.path().join("staging").to_string_lossy().to_string();
        let sink =
            PairwiseResultSink::new(&root, Some(&staging), "run1", WriteMode::Overwrite, &[], 1)
                .expect("sink");
        let mut rows = PairRows::with_capacity(1, 1);
        rows.estimates.push(0, estimate_row("outcome", "exposure"));
        sink.stage_group(vec![rows], 1).expect("stage row");

        sink.abort().expect("abort staged run");

        assert!(walk_parquet(std::path::Path::new(&root)).is_empty());
    }

    /// The write-mode preflight runs before any repository is constructed, so a
    /// rejected run leaves nothing behind.
    #[test]
    fn error_if_exists_rejects_a_populated_table_root() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("out").to_string_lossy().to_string();
        let staging = dir.path().join("staging").to_string_lossy().to_string();
        std::fs::create_dir_all(format!("{root}/{}", tables::MR_RESULTS)).expect("precreate");

        let err = PairwiseResultSink::new(
            &root,
            Some(&staging),
            "run1",
            WriteMode::ErrorIfExists,
            &[],
            1,
        )
        .expect_err("an existing table root must be refused");
        assert!(err.to_string().contains(tables::MR_RESULTS), "{err}");
        assert!(
            !std::path::Path::new(&staging).exists(),
            "a refused run must not have created a staging directory"
        );
    }

    /// The fix this module's docs describe, as an executable fact: a pairwise run must
    /// not be refused because the *network* stage already wrote into the shared output
    /// root. Before the preflight was scoped to `tables::PAIRWISE` this failed, which
    /// made two stages of one pipeline mutually exclusive under `ErrorIfExists` — the
    /// one write mode that catches a genuine collision.
    #[test]
    fn error_if_exists_ignores_a_table_this_stage_does_not_write() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("out").to_string_lossy().to_string();
        let staging = dir.path().join("staging").to_string_lossy().to_string();
        std::fs::create_dir_all(format!("{root}/{}", tables::CAUSAL_NETWORK)).expect("precreate");

        PairwiseResultSink::new(
            &root,
            Some(&staging),
            "run1",
            WriteMode::ErrorIfExists,
            &[],
            1,
        )
        .expect("a network table this stage cannot write must not block it");
    }

    /// The converse, which is what stops the fix from being a hole: the tables this
    /// stage *does* write are still guarded, one by one.
    #[test]
    fn error_if_exists_still_rejects_each_table_this_stage_writes() {
        for table in tables::PAIRWISE {
            let dir = tempdir().expect("tempdir");
            let root = dir.path().join("out").to_string_lossy().to_string();
            let staging = dir.path().join("staging").to_string_lossy().to_string();
            std::fs::create_dir_all(format!("{root}/{table}")).expect("precreate");

            let err = PairwiseResultSink::new(
                &root,
                Some(&staging),
                "run1",
                WriteMode::ErrorIfExists,
                &[],
                1,
            )
            .expect_err("an existing table root must be refused");
            assert!(err.to_string().contains(table), "{table}: {err}");
        }
    }

    /// A pairwise run must not stand up a repository for the network table: each one
    /// creates a staging directory, a writer thread, and a compaction pool, and this
    /// stage has no method that can send it a row.
    #[test]
    fn no_staging_directory_is_created_for_the_network_table() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("out").to_string_lossy().to_string();
        let staging = dir.path().join("staging").to_string_lossy().to_string();

        let sink =
            PairwiseResultSink::new(&root, Some(&staging), "run1", WriteMode::Overwrite, &[], 1)
                .expect("sink");
        sink.finalize().expect("finalized");

        for table in tables::PAIRWISE {
            assert!(
                std::path::Path::new(&format!("{staging}/{table}")).exists(),
                "{table} is staged by this stage"
            );
        }
        assert!(
            !std::path::Path::new(&format!("{staging}/{}", tables::CAUSAL_NETWORK)).exists(),
            "a pairwise run must not stage a table it cannot write"
        );
    }

    #[test]
    fn overwrite_accepts_an_existing_table_root() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("out").to_string_lossy().to_string();
        let staging = dir.path().join("staging").to_string_lossy().to_string();
        std::fs::create_dir_all(format!("{root}/{}", tables::MR_RESULTS)).expect("precreate");

        PairwiseResultSink::new(&root, Some(&staging), "run1", WriteMode::Overwrite, &[], 1)
            .expect("overwrite must be accepted");
    }

    fn walk_parquet(root: &std::path::Path) -> Vec<PathBuf> {
        let mut found = Vec::new();
        let Ok(entries) = std::fs::read_dir(root) else {
            return found;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                found.extend(walk_parquet(&path));
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                found.push(path);
            }
        }
        found
    }
}
