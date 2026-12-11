//! Single-call construction for a fully-wired [`MetaSink`].
//!
//! [`MetaSinkBuilder`] is the assembly point for:
//!
//! - the [`crate::meta::aggregator::VariantMetaAggregator`] (selected by
//!   [`MetaMethodDescriptor`]),
//! - the [`MinCohortFilter`] gate,
//! - the partitioned [`crate::gwas::StagingResultsRepository<MetaResult>`]
//!   sink (writes flow to local disk under
//!   `staging_dir/staging_run_id/`, then per-partition compaction uploads
//!   one leaf per partition to `final_output_dir`, named after the
//!   metadata session run id as `<session_run_id>-part-001.parquet` so the
//!   filename maps to the run's metadata sidecar).
//!
//! Planned-partition write-mode admission is decided before repository
//! construction; the session id chooses the published leaf name only.
//!
//! The builder takes the cohort identity as `Arc<CohortResolver>` rather
//! than a `&[String]` so the source (replay) and the runner (streaming)
//! both pass in the canonical resolver they already own; there is no
//! second cohort cache anywhere in the call graph.
//!
//! Publication identity vs staging identity: the staging id isolates the
//! local scratch tree; the session id names the published leaf. They are
//! separate builder inputs so the inline path can stage under a fresh
//! GWAS UUID while naming its leaves after the meta session's own id.
//!
//! `build()` returns a [`MetaSink`]. The streaming path wraps it in
//! [`crate::meta::inline_observer::MetaBlockObserver::start`]; the replay
//! path drives it via
//! [`crate::meta::replay_driver::MetaReplayDriver::run`].

use std::sync::Arc;

use std::collections::{BTreeMap, BTreeSet};

use log::{error, info};

use crate::meta::aggregator::{MetaMethodDescriptor, IVW_FE_METHOD_DESCRIPTOR};
use crate::meta::cohort_resolver::CohortResolver;
use crate::meta::contribution::CohortAdmission;
use crate::meta::regression_allowlist::RegressionAllowlist;
use crate::meta::result_record::{MetaResult, META_PARTITION_COLUMNS};
use crate::meta::sink::{MetaSink, MetaSkipSet, MinCohortFilter};
use crate::results_repo::ResultsRepository;
use empiroar_results::{CompactedFileName, PartitionConfig};

use empiroar_results::StagingResultsRepository;
use empiroar_storage::{StorageBackend, WriteMode, WriteModeSupport};

/// Upper bound on the number of cohorts a single meta-analysis pipeline
/// accepts. Bounds the dense `direction` string and the per-variant
/// contribution buffer so an over-cap run is rejected up front rather
/// than discovered partway through a worker block.
pub const MAX_COHORTS: usize = 64;

pub struct MetaSinkBuilder<'a> {
    staging_dir: &'a str,
    /// Staging-isolation key: the sink stages under
    /// `staging_dir/<staging_run_id>/<process>/`. Deliberately independent of
    /// the published leaf name so a caller's staging scheme (a fresh UUID, a
    /// session id) never repurposes the filename identity.
    staging_run_id: &'a str,
    /// The metadata session run id that names every published leaf
    /// (`<session_run_id>-part-001.parquet`). Distinct from
    /// [`Self::staging_run_id`]: the inline path stages under a fresh GWAS
    /// UUID while naming its leaves after the meta session's own id.
    session_run_id: &'a str,
    final_output_dir: &'a str,
    final_storage: Arc<dyn StorageBackend>,
    resolver: Arc<CohortResolver>,
    /// Admitted and enforced against the output root by [`Self::build`]
    /// before the repository is constructed (and before any compute). Meta
    /// supports every mode, so admission never refuses here:
    ///
    /// - `Overwrite` deletes each planned partition first; the repository
    ///   always merge-compacts, so the directories must be gone before it
    ///   exists.
    /// - `ErrorIfExists` refuses when any planned partition already holds
    ///   parquet, naming the count and the first few conflicting keys.
    /// - `AppendSkipExisting` leaves every existing planned partition
    ///   untouched: the sink drops rows targeting them before staging
    ///   ([`MetaSkipSet`]).
    write_mode: WriteMode,
    /// `(phenotype_id, chrom)` partitions this run will write. Empty until
    /// [`Self::planned_partitions`].
    planned_partitions: Vec<(String, String)>,
    /// Skip pairs already scanned by the caller. `None` means build scans.
    precomputed_skip: Option<Vec<(String, String)>>,
    compaction_workers: usize,
    /// Staging writers. `1` keeps the repository's one writer thread.
    writer_pool_size: usize,
    /// Whether a published partition is committed, so a later abort keeps
    /// it. Off for replay, whose partitions roll back together.
    commits_partitions: bool,
    min_cohorts: usize,
    min_cohort_mcc: u32,
    /// Builder default is [`CohortAdmission::OFF`] so an unupdated test sink
    /// keeps the off admission. Production wiring always sets the policy.
    cohort_admission: CohortAdmission,
    /// Types that may enter the pool. The default excludes Fisher's exact
    /// and `None`. [`RegressionAllowlist::ALL`] admits both.
    regression_types: RegressionAllowlist,
    require_all_cohorts: bool,
    method: MetaMethodDescriptor,
}

impl<'a> MetaSinkBuilder<'a> {
    /// Assemble a fully-wired sink.
    ///
    /// # Arguments
    /// * `staging_dir` - Local scratch root the repository stages batches
    ///   under; `staging_dir/<staging_run_id>/<process>/`.
    /// * `staging_run_id` - Staging-isolation key only. It never names a
    ///   published object; callers pick their own scheme (the replay path
    ///   reuses the session id so two same-process replays cannot collide,
    ///   the inline path a fresh UUID).
    /// * `session_run_id` - The metadata session's own run id. Names every
    ///   published leaf as `<session_run_id>-part-001.parquet` so the filename
    ///   maps to that run's metadata sidecar, independently of write-mode admission.
    /// * `final_output_dir` - Final output root the compacted leaves publish
    ///   to.
    /// * `final_storage` - Backend serving `final_output_dir`.
    /// * `resolver` - Canonical cohort identity; shared with the aggregator.
    pub fn new(
        staging_dir: &'a str,
        staging_run_id: &'a str,
        session_run_id: &'a str,
        final_output_dir: &'a str,
        final_storage: Arc<dyn StorageBackend>,
        resolver: Arc<CohortResolver>,
    ) -> Self {
        Self {
            staging_dir,
            staging_run_id,
            session_run_id,
            final_output_dir,
            final_storage,
            resolver,
            write_mode: WriteMode::ErrorIfExists,
            planned_partitions: Vec::new(),
            precomputed_skip: None,
            compaction_workers: 2,
            writer_pool_size: 1,
            commits_partitions: false,
            min_cohorts: 2,
            min_cohort_mcc: 5,
            cohort_admission: CohortAdmission::OFF,
            regression_types: RegressionAllowlist::DEFAULT,
            require_all_cohorts: false,
            method: IVW_FE_METHOD_DESCRIPTOR,
        }
    }

    pub fn method(mut self, method: MetaMethodDescriptor) -> Self {
        self.method = method;
        self
    }

    pub fn min_cohorts(mut self, n: usize) -> Self {
        self.min_cohorts = n;
        self
    }

    /// `0` admits every cohort row. Otherwise a row is a contribution only
    /// when its `min_cell_count` is at least this threshold.
    pub fn min_cohort_mcc(mut self, threshold: u32) -> Self {
        self.min_cohort_mcc = threshold;
        self
    }

    /// The only way both paths set the per-row MCC and MAC gates.
    /// The default is [`CohortAdmission::OFF`].
    pub fn cohort_admission(mut self, admission: CohortAdmission) -> Self {
        self.cohort_admission = admission;
        self
    }

    /// Regression types that may enter the pool. The default excludes
    /// Fisher's exact and `None`. [`RegressionAllowlist::ALL`] admits both.
    pub fn regression_types(mut self, types: RegressionAllowlist) -> Self {
        self.regression_types = types;
        self
    }

    pub fn require_all_cohorts(mut self, on: bool) -> Self {
        self.require_all_cohorts = on;
        self
    }

    /// Set the write mode. [`Self::build`] enforces it against
    /// [`Self::planned_partitions`] and the output root before the
    /// repository is constructed; see the `write_mode` field for the
    /// per-mode semantics.
    pub fn write_mode(mut self, mode: WriteMode) -> Self {
        self.write_mode = mode;
        self
    }

    /// Name the phenotype/chrom partitions this run will write.
    ///
    /// Required for `Overwrite` to replace them. A caller that has not
    /// discovered its groups yet leaves this empty, and overwrite then deletes
    /// nothing.
    pub fn planned_partitions(mut self, partitions: Vec<(String, String)>) -> Self {
        self.planned_partitions = partitions;
        self
    }

    /// Install a skip set the caller already scanned.
    ///
    /// Append-skip-existing lists the output once, before the GWAS footer
    /// read. [`Self::build`] must not list it again. Other write modes ignore
    /// this and scan or replace.
    pub fn precomputed_skip(mut self, skipped: Vec<(String, String)>) -> Self {
        self.precomputed_skip = Some(skipped);
        self
    }

    pub fn compaction_workers(mut self, n: usize) -> Self {
        self.compaction_workers = n.max(1);
        self
    }

    /// Staging writer threads. `1` is a single writer. Replay passes
    /// `min(4, threads)`. Must be applied before the first `store_batch`.
    pub fn writer_pool_size(mut self, n: usize) -> Self {
        self.writer_pool_size = n.max(1);
        self
    }

    /// Commit each partition [`MetaSink::publish_partitions`] publishes, so
    /// a later abort or cancel keeps it and a store into it is refused.
    /// Inline meta only: replay keeps all-or-nothing rollback.
    pub(crate) fn commit_partitions(mut self) -> Self {
        self.commits_partitions = true;
        self
    }

    /// Build a fully-wired sink. Cohort identity is read from the resolver
    /// the caller already owns; the resolver `Arc` is shared with the
    /// aggregator and surfaced via [`MetaSink::resolver`] for any
    /// downstream collaborator that needs a view.
    pub fn build(self) -> Result<MetaSink, Box<dyn std::error::Error>> {
        let write_mode = WriteModeSupport {
            overwrite: true,
            append_skip_existing: true,
        }
        .admit(
            (),
            self.write_mode,
            "meta",
            "per-(phenotype, chromosome) meta partitions",
        )?
        .mode();
        let n_cohorts = self.resolver.len();
        if n_cohorts < 1 {
            return Err("meta-analysis requires at least 1 cohort".into());
        }
        if n_cohorts > MAX_COHORTS {
            return Err(format!(
                "meta-analysis supports up to {} cohorts; got {}",
                MAX_COHORTS, n_cohorts
            )
            .into());
        }
        if self.min_cohorts < 1 {
            return Err("meta min-cohorts must be at least 1".into());
        }
        if self.min_cohorts > n_cohorts {
            return Err(format!(
                "meta min-cohorts ({}) exceeds the number of cohorts ({n_cohorts})",
                self.min_cohorts
            )
            .into());
        }
        // Write-mode preflight, before the repository exists: the repository
        // always merge-compacts, so by the time a row reaches it the decision
        // about existing output must already have been made. Both meta paths
        // (standalone replay and inline) build their sink here, so this is
        // the single choke point that gives the mode meaning for meta output.
        let skipped = match write_mode {
            WriteMode::Overwrite => {
                replace_planned_meta_partitions(
                    self.final_storage.as_ref(),
                    self.final_output_dir,
                    &self.planned_partitions,
                )?;
                MetaSkipSet::default()
            }
            WriteMode::ErrorIfExists => {
                let conflicts = existing_planned_meta_partitions(
                    self.final_storage.as_ref(),
                    self.final_output_dir,
                    &self.planned_partitions,
                )?;
                if !conflicts.is_empty() {
                    error!(
                        "Cannot write: {} planned meta partition(s) already exist \
                         (error-if-exists mode)",
                        conflicts.len()
                    );
                    for conflict in conflicts.iter().take(3) {
                        error!("  - {}", conflict.key);
                    }
                    if conflicts.len() > 3 {
                        error!("  ... and {} more", conflicts.len() - 3);
                    }
                    return Err(format!(
                        "Meta partitions already exist (error-if-exists mode). {} conflicting \
                         partition(s) found: {} (use --write-mode overwrite or \
                         append-skip-existing)",
                        conflicts.len(),
                        conflicts
                            .iter()
                            .take(3)
                            .map(|conflict| conflict.key.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                    .into());
                }
                MetaSkipSet::default()
            }
            WriteMode::AppendSkipExisting => {
                let skipped = if let Some(skipped) = self.precomputed_skip {
                    skipped
                } else {
                    existing_planned_meta_partitions(
                        self.final_storage.as_ref(),
                        self.final_output_dir,
                        &self.planned_partitions,
                    )?
                    .into_iter()
                    .map(|partition| partition.pair)
                    .collect()
                };
                if !skipped.is_empty() {
                    info!(
                        "Meta append-skip-existing: leaving {} existing planned partition(s) \
                         unwritten",
                        skipped.len()
                    );
                }
                MetaSkipSet::from_pairs(skipped)
            }
        };

        let aggregator = self.method.build_aggregator(self.resolver.clone());

        let filter = MinCohortFilter {
            min_cohorts: self.min_cohorts,
            require_all_cohorts: self.require_all_cohorts,
            n_cohorts,
        };

        // Meta partitions by (phenotype_id, chrom). There is no sample_set_id
        // dimension on meta output: a meta row is, by construction, the
        // aggregate across all cohorts for a given (phenotype, variant). The
        // list comes from `MetaResult`'s own table rather than being spelled
        // again here, so it cannot drift from `meta_physical_schema()`.
        let partition_config =
            PartitionConfig::new(crate::meta::result_record::meta_partitioned_schema())?;

        // The published leaf is named after the metadata session id, not the
        // staging id, so the filename maps to its metadata sidecar. The
        // planned-partition write-mode decision above precedes repository
        // construction; naming does not grant permission to reuse a partition.
        let file_name = CompactedFileName::first_run_part(self.session_run_id).map_err(
            |e| -> Box<dyn std::error::Error> {
                format!("meta output leaf for run '{}': {e}", self.session_run_id).into()
            },
        )?;
        let staging = StagingResultsRepository::<MetaResult>::new_with_writer_pool(
            self.staging_dir,
            self.staging_run_id,
            self.final_output_dir,
            self.final_storage.clone(),
            partition_config,
            self.compaction_workers,
            self.writer_pool_size,
        )
        .map_err(|e| -> Box<dyn std::error::Error> {
            format!("failed to construct meta staging repo: {e}").into()
        })?
        .with_compacted_file_name(file_name);
        let staging = if self.commits_partitions {
            staging.with_partition_commits()
        } else {
            staging
        };

        let staging = Arc::new(staging);
        let repo: Arc<dyn ResultsRepository<MetaResult>> = staging.clone();

        Ok(MetaSink::new(
            aggregator,
            self.resolver,
            filter,
            repo,
            self.regression_types,
        )
        .with_min_cohort_mcc(self.min_cohort_mcc)
        .with_cohort_admission(self.cohort_admission)
        .with_skipped_partitions(skipped)
        .with_staging_repo(staging))
    }
}

/// The relative Hive key of a meta partition, e.g.
/// `phenotype_id=qt/chrom=chr1`. Byte-identical to both the writer's
/// directory segments and the keys [`scan_existing_partitions_with_storage`]
/// returns, because values are never escaped (charset-validated, then
/// rendered verbatim) -- so set-equality against a scan is exact.
pub(crate) fn meta_partition_key(
    phenotype_id: &str,
    chrom: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    let phenotype_segment = empiroar_storage::partition_encoding::build_partition_segment(
        META_PARTITION_COLUMNS[0],
        phenotype_id,
    )
    .map_err(|e| format!("invalid meta phenotype id '{phenotype_id}': {e}"))?;
    let chrom_segment = empiroar_storage::partition_encoding::build_partition_segment(
        META_PARTITION_COLUMNS[1],
        chrom,
    )
    .map_err(|e| format!("invalid meta chrom '{chrom}': {e}"))?;
    Ok(format!("{phenotype_segment}/{chrom_segment}"))
}

/// Delete each planned `phenotype_id=/chrom=` directory. The output root and
/// `metadata/` stay. A partition absent from `planned` stays too.
fn replace_planned_meta_partitions(
    storage: &dyn StorageBackend,
    output_dir: &str,
    planned: &[(String, String)],
) -> Result<(), Box<dyn std::error::Error>> {
    let root = output_dir.trim_end_matches('/');
    let mut seen = BTreeSet::new();
    for (phenotype_id, chrom) in planned {
        if !seen.insert((phenotype_id.as_str(), chrom.as_str())) {
            continue;
        }
        let key = meta_partition_key(phenotype_id, chrom)?;
        let dir = format!("{root}/{key}");
        storage
            .remove_dir_all(&dir)
            .map_err(|e| format!("failed to replace meta partition '{dir}': {e}"))?;
    }
    Ok(())
}

/// A planned meta partition the output root already holds: its
/// `(phenotype_id, chrom)` pair plus the partition's rendered Hive key.
///
/// The scan needs the rendered key anyway (it is what the listed partitions
/// are matched against), so returning it beside the pair means each key is
/// built exactly once and every consumer -- the `error-if-exists` conflict
/// report, the `append-skip-existing` skip set, the inline all-skipped
/// probe -- reuses the scan's value instead of re-rendering (and
/// re-validating) the same pair again.
pub(crate) struct ExistingPlannedMetaPartition {
    /// The partition identity, `(phenotype_id, chrom)`: what the skip set
    /// and the inline partial-cohort refusal work in.
    pub(crate) pair: (String, String),
    /// The rendered Hive key, e.g. `phenotype_id=qt/chrom=chr1`, built by
    /// [`meta_partition_key`] during the scan and byte-identical to both
    /// the writer's directory segments and the scan's listed keys.
    pub(crate) key: String,
}

/// The planned `(phenotype_id, chrom)` partitions that already hold parquet
/// in the output root, sorted (phenotype, then chrom), each carrying its
/// rendered Hive key ([`ExistingPlannedMetaPartition`]) so no caller ever
/// re-renders it.
///
/// The listing error propagates rather than degrading to "nothing exists":
/// an empty set from a failed list would make `error-if-exists` miss its
/// conflict and `append-skip-existing` rewrite completed partitions, both
/// with a zero exit code. A missing or empty root lists as empty, so a first
/// run into a fresh output still succeeds.
///
/// Arguments: `storage` is the meta output backend, `output_dir` is its root,
/// and `planned` contains the phenotype/chromosome pairs this run needs.
/// Inline GWAS also uses this read-only probe before its all-work-skipped
/// return, where constructing a staging repository would serve no purpose.
pub(crate) fn existing_planned_meta_partitions(
    storage: &dyn StorageBackend,
    output_dir: &str,
    planned: &[(String, String)],
) -> Result<Vec<ExistingPlannedMetaPartition>, Box<dyn std::error::Error>> {
    let partition_columns: Vec<String> = META_PARTITION_COLUMNS
        .iter()
        .map(|column| column.to_string())
        .collect();
    let existing = empiroar_storage::scan_existing_partitions_with_storage(
        output_dir,
        &partition_columns,
        storage,
    )
    .map_err(|e| {
        format!("failed to scan meta output '{output_dir}' for existing partitions: {e}")
    })?;
    // Keyed by pair so the result stays deduplicated and ordered (phenotype,
    // then chrom) exactly as the pair-only scan was; the value is the key the
    // membership test below just rendered, retained so the conflict report
    // reuses it.
    let mut existing_planned = BTreeMap::new();
    for (phenotype_id, chrom) in planned {
        let key = meta_partition_key(phenotype_id, chrom)?;
        if existing.contains(&key) {
            existing_planned.insert((phenotype_id.clone(), chrom.clone()), key);
        }
    }
    Ok(existing_planned
        .into_iter()
        .map(|(pair, key)| ExistingPlannedMetaPartition { pair, key })
        .collect())
}

/// `(phenotype_id, chrom)` pairs already present among `planned`.
///
/// Replay lists the output once and installs this set on the sink, so
/// [`MetaSinkBuilder::build`] does not list it again. The rendered keys stay
/// inside the crate.
pub fn existing_planned_meta_partition_pairs(
    storage: &dyn StorageBackend,
    output_dir: &str,
    planned: &[(String, String)],
) -> Result<Vec<(String, String)>, Box<dyn std::error::Error>> {
    Ok(
        existing_planned_meta_partitions(storage, output_dir, planned)?
            .into_iter()
            .map(|partition| partition.pair)
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_storage::LocalStorageBackend;
    use tempfile::tempdir;

    fn resolver_with(cohorts: Vec<String>) -> Arc<CohortResolver> {
        Arc::new(CohortResolver::new(cohorts))
    }

    fn build_with_resolver(
        staging: &str,
        run_id: &str,
        final_dir: &str,
        resolver: Arc<CohortResolver>,
    ) -> Result<MetaSink, Box<dyn std::error::Error>> {
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        // Staging id and session id take the same value here: these tests
        // exercise one sink at a time, so the distinction the builder
        // enforces is invisible to them.
        MetaSinkBuilder::new(staging, run_id, run_id, final_dir, storage, resolver).build()
    }

    fn build_at(
        staging: &std::path::Path,
        final_dir: &std::path::Path,
        cohorts: Vec<String>,
        min_cohorts: usize,
    ) -> Result<MetaSink, Box<dyn std::error::Error>> {
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        MetaSinkBuilder::new(
            staging.to_str().unwrap(),
            "run-1",
            "run-1",
            final_dir.to_str().unwrap(),
            storage,
            resolver_with(cohorts),
        )
        .min_cohorts(min_cohorts)
        .build()
    }

    #[test]
    fn build_accepts_one_cohort_when_min_cohorts_is_one() {
        let staging = tempdir().unwrap();
        let final_dir = tempdir().unwrap();
        build_at(
            staging.path(),
            final_dir.path(),
            vec!["pop1".to_string()],
            1,
        )
        .expect("one cohort and min_cohorts 1 must build");
    }

    #[test]
    fn build_rejects_min_cohorts_zero() {
        let staging = tempdir().unwrap();
        let final_dir = tempdir().unwrap();
        let err = build_at(
            staging.path(),
            final_dir.path(),
            vec!["pop1".to_string()],
            0,
        )
        .err()
        .expect("min_cohorts 0 must be rejected");
        let message = err.to_string();
        assert!(
            message.contains("min-cohorts must be at least 1"),
            "{message}"
        );
    }

    #[test]
    fn build_rejects_min_cohorts_above_cohort_count() {
        let staging = tempdir().unwrap();
        let final_dir = tempdir().unwrap();
        let err = build_at(
            staging.path(),
            final_dir.path(),
            vec!["pop1".to_string()],
            2,
        )
        .err()
        .expect("min_cohorts 2 with one cohort must be rejected");
        let message = err.to_string();
        assert!(
            message.contains("min-cohorts (2) exceeds the number of cohorts (1)"),
            "{message}"
        );
    }

    #[test]
    fn build_rejects_zero_cohorts() {
        let staging = tempdir().unwrap();
        let final_dir = tempdir().unwrap();
        let err = build_at(staging.path(), final_dir.path(), Vec::new(), 1)
            .err()
            .expect("zero cohorts must be rejected");
        let message = err.to_string();
        assert!(message.contains("requires at least 1 cohort"), "{message}");
    }

    #[test]
    fn build_rejects_more_than_max_cohorts() {
        let staging = tempdir().unwrap();
        let final_dir = tempdir().unwrap();
        let cohorts: Vec<String> = (0..MAX_COHORTS + 1).map(|i| format!("pop{i}")).collect();
        let resolver = resolver_with(cohorts);
        let err = build_with_resolver(
            staging.path().to_str().unwrap(),
            "run-2",
            final_dir.path().to_str().unwrap(),
            resolver,
        )
        .err()
        .expect("build must reject more than MAX_COHORTS");
        let msg = err.to_string();
        assert!(
            msg.contains(&MAX_COHORTS.to_string()),
            "error must mention the cap; got {msg:?}"
        );
        assert!(
            msg.contains(&(MAX_COHORTS + 1).to_string()),
            "error must mention the actual count; got {msg:?}"
        );
    }

    #[test]
    fn build_accepts_exactly_max_cohorts_and_finalizes_clean() {
        let staging = tempdir().unwrap();
        let final_dir = tempdir().unwrap();
        let cohorts: Vec<String> = (0..MAX_COHORTS).map(|i| format!("pop{i}")).collect();
        let resolver = resolver_with(cohorts);
        let sink = build_with_resolver(
            staging.path().to_str().unwrap(),
            "run-3",
            final_dir.path().to_str().unwrap(),
            resolver,
        )
        .expect("build must accept exactly MAX_COHORTS");
        // Empty pivot, no rows accepted: finalize must still succeed.
        sink.finalize().expect("finalize empty sink");
    }

    /// The builder default is the production list. A Fisher row that clears
    /// the cell-count and MAC gates is excluded, and its standard error is
    /// not resolved. Passing [`RegressionAllowlist::ALL`] is what pools it.
    #[test]
    fn default_build_keeps_fisher_exact_out_of_the_pool() {
        let staging = tempdir().unwrap();
        let final_dir = tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let resolver = resolver_with(vec!["pop1".to_string(), "pop2".to_string()]);
        let phe: Arc<str> = Arc::from("phe");
        let chr: Arc<str> = Arc::from("chr1");
        let mut score_a = input_row("pop1", &phe, &chr);
        score_a.beta = Some(0.2);
        let mut score_b = input_row("pop2", &phe, &chr);
        score_b.beta = Some(0.3);
        let mut fisher = input_row("pop2", &phe, &chr);
        fisher.regression_type = crate::entities::RegressionType::FisherExact;
        fisher.beta = Some(0.4);
        fisher.standard_error = None;
        fisher.chi_square = Some(4.0);
        fisher.p_value = 0.045;
        fisher.min_cell_count = 10;
        fisher.n_alt_alleles = 200;
        fisher.n_ref_alleles = 1800;

        let mut sink = MetaSinkBuilder::new(
            staging.path().to_str().unwrap(),
            "run-default-list",
            "run-default-list",
            final_dir.path().to_str().unwrap(),
            storage,
            resolver,
        )
        .build()
        .expect("default build");
        sink.accept(vec![score_a, score_b, fisher]);
        sink.flush_block().unwrap();
        let counters = sink.finalize().unwrap();
        assert_eq!(counters.n_dropped_regression_type, 1);
        assert_eq!(counters.n_dropped_fisher_se_from_p, 0);
        assert_eq!(counters.n_dropped_no_usable_se, 0);
        assert_eq!(counters.n_meta_records, 1);
    }

    fn stored_keys(store: &object_store::memory::InMemory) -> Vec<String> {
        use futures::StreamExt;
        use object_store::ObjectStore;
        let mut keys: Vec<String> = futures::executor::block_on(
            store
                .list(None)
                .map(|meta| meta.expect("list in-memory store").location.to_string())
                .collect(),
        );
        keys.sort();
        keys
    }

    fn seed(store: &object_store::memory::InMemory, key: &str) {
        use object_store::ObjectStoreExt;
        futures::executor::block_on(store.put(
            &object_store::path::Path::from(key),
            object_store::PutPayload::from_static(b"stale"),
        ))
        .expect("seed in-memory store");
    }

    fn input_row<'a>(
        sample_set_id: &'a str,
        phenotype_id: &'a Arc<str>,
        chrom: &'a Arc<str>,
    ) -> crate::meta::input_row::MetaInputRow<'a> {
        crate::meta::input_row::MetaInputRow {
            sample_set_id,
            variant_id: "chr1:10:A:G",
            phenotype_id,
            chrom,
            position: 10,
            beta: Some(0.1),
            standard_error: Some(0.05),
            chi_square: None,
            regression_type: crate::entities::RegressionType::ScoreTest,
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
        }
    }

    const GWAS_DIR: &str = "s3://b/x/gwas_a_valid";
    const META_DIR: &str = "s3://b/x/gwas_a_meta_valid";
    const STALE_META: &str = "x/gwas_a_meta_valid/phenotype_id=phe/chrom=chr1/stale.parquet";
    const GWAS_LOOKALIKE: &str = "x/gwas_a_valid/phenotype_id=phe/chrom=chr1/data.parquet";

    /// A sink over the seeded store through a backend rooted at
    /// `backend_root`, planning `planned`. The seed puts one stale object at
    /// `phenotype_id=phe/chrom=chr1` under the meta root (an existing
    /// partition for the planned `chr1`) and a lookalike under the GWAS root
    /// (outside the meta backend's prefix, so a correctly scoped scan never
    /// sees it). The one id keys both staging and the published leaf name:
    /// these tests exercise one sink at a time, so the builder's
    /// staging/session split is invisible to them.
    fn mode_sink(
        mode: WriteMode,
        backend_root: &str,
        planned: Vec<(String, String)>,
        staging_run_id: &str,
        staging: &std::path::Path,
    ) -> (
        Arc<object_store::memory::InMemory>,
        Result<MetaSink, Box<dyn std::error::Error>>,
    ) {
        crate::test_support::accept_test_storage_policy();
        let store = Arc::new(object_store::memory::InMemory::new());
        seed(&store, STALE_META);
        seed(&store, GWAS_LOOKALIKE);
        let storage: Arc<dyn StorageBackend> = Arc::new(
            empiroar_storage::ObjectStoreBackend::over_store(store.clone(), backend_root).unwrap(),
        );
        let sink = MetaSinkBuilder::new(
            staging.to_str().unwrap(),
            staging_run_id,
            staging_run_id,
            META_DIR,
            storage,
            resolver_with(vec!["pop1".to_string(), "pop2".to_string()]),
        )
        .write_mode(mode)
        .planned_partitions(planned)
        .build();
        (store, sink)
    }

    /// A seeded store and an Overwrite sink for `META_DIR` over a backend
    /// rooted at `backend_root`.
    fn overwrite_meta_sink(
        backend_root: &str,
        staging: &std::path::Path,
    ) -> (
        Arc<object_store::memory::InMemory>,
        Result<MetaSink, Box<dyn std::error::Error>>,
    ) {
        mode_sink(
            WriteMode::Overwrite,
            backend_root,
            vec![("phe".to_string(), "chr1".to_string())],
            "run-remote",
            staging,
        )
    }

    /// A remote meta dir that is a sibling of the GWAS output, written
    /// through a backend rooted at the meta dir. The Overwrite pre-delete and
    /// the finalize upload stay under the meta dir.
    #[test]
    fn a_meta_rooted_remote_backend_writes_meta_only_under_the_meta_dir() {
        let staging = tempdir().unwrap();
        let (store, sink) = overwrite_meta_sink(META_DIR, staging.path());
        let mut sink = sink.expect("build sink");
        let phenotype: Arc<str> = Arc::from("phe");
        let chrom: Arc<str> = Arc::from("chr1");
        sink.accept([
            input_row("pop1", &phenotype, &chrom),
            input_row("pop2", &phenotype, &chrom),
        ]);
        sink.finalize().expect("finalize sink");

        assert_eq!(
            stored_keys(&store),
            vec![
                "x/gwas_a_meta_valid/phenotype_id=phe/chrom=chr1/run-remote-part-001.parquet"
                    .to_string(),
                GWAS_LOOKALIKE.to_string(),
            ]
        );
    }

    /// The earlier, broken wiring: a meta sink over the GWAS-rooted backend. Its
    /// Overwrite pre-delete targets a sibling of that root, which the backend
    /// refuses, so the run fails before deleting or writing anything.
    #[test]
    fn a_gwas_rooted_backend_refuses_to_clear_the_sibling_meta_dir() {
        let staging = tempdir().unwrap();
        let (store, sink) = overwrite_meta_sink(GWAS_DIR, staging.path());

        let err = sink.err().expect("the sibling pre-delete must be refused");
        assert!(err.to_string().contains("refuses to remove"), "{err}");
        assert_eq!(
            stored_keys(&store),
            vec![STALE_META.to_string(), GWAS_LOOKALIKE.to_string()]
        );
    }

    // ---- run-named publication ----

    use arrow::array::{ArrayRef, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter as TestArrowWriter;
    use std::fs;

    /// The partition every driven row of the naming tests targets.
    const PLANNED_KEY: &str = "phenotype_id=phe/chrom=chr1";

    /// Every `.parquet` leaf under `root`, as Hive-relative paths, sorted.
    fn leaf_names(root: &std::path::Path) -> Vec<String> {
        let mut leaves = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "parquet") {
                    leaves.push(
                        path.strip_prefix(root)
                            .unwrap()
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
            }
        }
        leaves.sort();
        leaves
    }

    /// Write a one-row parquet leaf whose only column is `foreign_column`:
    /// the schema-incompatible sibling an earlier foreign writer left.
    fn write_foreign_leaf(dir: &std::path::Path, name: &str) {
        fs::create_dir_all(dir).unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "foreign_column",
            DataType::Utf8,
            false,
        )]));
        let columns: Vec<ArrayRef> = vec![Arc::new(StringArray::from(vec!["x"]))];
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let mut bytes = Vec::new();
        let mut writer = TestArrowWriter::try_new(&mut bytes, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        fs::write(dir.join(name), bytes).unwrap();
    }

    /// Build a sink for one driven block of `pooled` rows in the planned
    /// partition, under session id `session` and write `mode`, and finalize.
    fn run_sink(
        staging: &std::path::Path,
        final_dir: &std::path::Path,
        session: &str,
        mode: WriteMode,
        planned: Vec<(String, String)>,
    ) {
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let mut sink = MetaSinkBuilder::new(
            staging.to_str().unwrap(),
            &format!("staging-{session}"),
            session,
            final_dir.to_str().unwrap(),
            storage,
            resolver_with(vec!["pop1".to_string(), "pop2".to_string()]),
        )
        .min_cohort_mcc(0)
        .write_mode(mode)
        .planned_partitions(planned)
        .build()
        .expect("build sink");
        let phenotype: Arc<str> = Arc::from("phe");
        let chrom: Arc<str> = Arc::from("chr1");
        sink.accept([
            input_row("pop1", &phenotype, &chrom),
            input_row("pop2", &phenotype, &chrom),
        ]);
        sink.finalize().expect("finalize sink");
    }

    /// The published leaf is named after the metadata session id, not the
    /// staging id the sink isolates its scratch tree under.
    #[test]
    fn build_publishes_leaves_named_after_the_session_run_id() {
        let staging = tempdir().unwrap();
        let final_dir = tempdir().unwrap();
        run_sink(
            staging.path(),
            final_dir.path(),
            "session-run",
            WriteMode::ErrorIfExists,
            vec![],
        );

        assert_eq!(
            leaf_names(final_dir.path()),
            vec!["phenotype_id=phe/chrom=chr1/session-run-part-001.parquet".to_string()]
        );
    }

    /// Overwrite clears the planned partitions first — the removal covers
    /// obsolete run-named leaves, while a partition the run does not plan
    /// keeps its leaves.
    #[test]
    fn an_overwrite_build_removes_every_leaf_of_the_planned_partition() {
        let staging = tempdir().unwrap();
        let final_dir = tempdir().unwrap();
        let planned_dir = final_dir.path().join(PLANNED_KEY);
        write_foreign_leaf(&planned_dir, "old-run-part-001.parquet");
        write_foreign_leaf(&planned_dir, "stale-leaf.parquet");
        let unplanned_dir = final_dir.path().join("phenotype_id=phe/chrom=chr2");
        write_foreign_leaf(&unplanned_dir, "untouched-run-part-001.parquet");
        let unplanned_bytes =
            fs::read(unplanned_dir.join("untouched-run-part-001.parquet")).unwrap();

        run_sink(
            staging.path(),
            final_dir.path(),
            "fresh-run",
            WriteMode::Overwrite,
            vec![("phe".to_string(), "chr1".to_string())],
        );

        assert_eq!(
            leaf_names(final_dir.path()),
            vec![
                "phenotype_id=phe/chrom=chr1/fresh-run-part-001.parquet".to_string(),
                "phenotype_id=phe/chrom=chr2/untouched-run-part-001.parquet".to_string(),
            ],
            "the planned partition holds only the new run's leaf"
        );
        assert_eq!(
            fs::read(unplanned_dir.join("untouched-run-part-001.parquet")).unwrap(),
            unplanned_bytes,
            "an unplanned partition is outside the cleanup scope"
        );
    }

    /// The default `error-if-exists` must be enforced, or a new run
    /// merge-compacts its rows into any existing partition. A planned
    /// partition the output already holds must be refused, by key, before
    /// the repository exists.
    #[test]
    fn error_if_exists_refuses_planned_partitions_the_output_already_holds() {
        let staging = tempdir().unwrap();
        let (store, sink) = mode_sink(
            WriteMode::ErrorIfExists,
            META_DIR,
            vec![
                ("phe".to_string(), "chr1".to_string()),
                ("phe".to_string(), "chr2".to_string()),
            ],
            "run-eie",
            staging.path(),
        );
        let err = sink
            .err()
            .expect("an existing planned partition must conflict");
        let message = err.to_string();
        assert!(message.contains("error-if-exists"), "{message}");
        assert!(message.contains("1 conflicting partition"), "{message}");
        assert!(
            message.contains("phenotype_id=phe/chrom=chr1"),
            "the error must name the conflicting key: {message}"
        );
        // Refused before any write: the seeded objects are untouched.
        assert_eq!(
            stored_keys(&store),
            vec![STALE_META.to_string(), GWAS_LOOKALIKE.to_string()]
        );
    }

    /// A root with no meta partitions is the first run: `error-if-exists`
    /// must succeed.
    #[test]
    fn error_if_exists_accepts_a_fresh_meta_root() {
        let staging = tempdir().unwrap();
        crate::test_support::accept_test_storage_policy();
        let store = Arc::new(object_store::memory::InMemory::new());
        let storage: Arc<dyn StorageBackend> = Arc::new(
            empiroar_storage::ObjectStoreBackend::over_store(store.clone(), META_DIR).unwrap(),
        );
        MetaSinkBuilder::new(
            staging.path().to_str().unwrap(),
            "run-fresh",
            "run-fresh",
            META_DIR,
            storage,
            resolver_with(vec!["pop1".to_string(), "pop2".to_string()]),
        )
        .planned_partitions(vec![("phe".to_string(), "chr1".to_string())])
        .build()
        .expect("a fresh root holds no conflict");
    }

    /// Conflict reporting must count and name each distinct existing planned
    /// partition once (a duplicated plan does not multiply the conflict),
    /// list the first keys in the scan's phenotype-then-chrom order, and
    /// never name a planned partition the output does not hold.
    #[test]
    fn error_if_exists_reports_each_conflicting_partition_once_in_scan_order() {
        let staging = tempdir().unwrap();
        crate::test_support::accept_test_storage_policy();
        let store = Arc::new(object_store::memory::InMemory::new());
        seed(
            &store,
            "x/gwas_a_meta_valid/phenotype_id=phe/chrom=chr1/stale.parquet",
        );
        seed(
            &store,
            "x/gwas_a_meta_valid/phenotype_id=phe/chrom=chr2/stale.parquet",
        );
        let storage: Arc<dyn StorageBackend> =
            Arc::new(empiroar_storage::ObjectStoreBackend::over_store(store, META_DIR).unwrap());
        // Deliberately unordered and duplicated, with a missing chr3, so
        // the report proves dedup, scan order, and non-conflict exclusion
        // rather than echoing the plan.
        let err = MetaSinkBuilder::new(
            staging.path().to_str().unwrap(),
            "run-dedup",
            "run-dedup",
            META_DIR,
            storage,
            resolver_with(vec!["pop1".to_string(), "pop2".to_string()]),
        )
        .planned_partitions(vec![
            ("phe".to_string(), "chr3".to_string()),
            ("phe".to_string(), "chr2".to_string()),
            ("phe".to_string(), "chr1".to_string()),
            ("phe".to_string(), "chr2".to_string()),
            ("phe".to_string(), "chr1".to_string()),
        ])
        .build()
        .err()
        .expect("the existing planned partitions must conflict");
        let message = err.to_string();
        assert!(
            message.contains("2 conflicting partition"),
            "duplicated plans must not multiply the conflict: {message}"
        );
        assert!(
            message.contains("phenotype_id=phe/chrom=chr1, phenotype_id=phe/chrom=chr2"),
            "the first keys must be the sorted, deduplicated conflicts: {message}"
        );
        assert!(
            !message.contains("chr3"),
            "a planned partition the output does not hold is not a conflict: {message}"
        );
    }

    /// A planned pair whose value cannot be rendered as a Hive segment must
    /// fail the build: the output scan renders every planned key, so the
    /// render error propagates from that single site before any mode arm
    /// runs. The pair+key carrier the scan returns exists so no consumer
    /// ever re-renders (and re-validates) those values.
    #[test]
    fn an_unrenderable_planned_partition_id_fails_the_build() {
        let staging = tempdir().unwrap();
        let final_dir = tempdir().unwrap();
        crate::test_support::accept_test_storage_policy();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let err = MetaSinkBuilder::new(
            staging.path().to_str().unwrap(),
            "run-invalid",
            "run-invalid",
            final_dir.path().to_str().unwrap(),
            storage,
            resolver_with(vec!["pop1".to_string(), "pop2".to_string()]),
        )
        .planned_partitions(vec![("phe/with/slashes".to_string(), "chr1".to_string())])
        .build()
        .err()
        .expect("an unrenderable planned pair must fail the build");
        assert!(
            err.to_string().contains("invalid meta phenotype id"),
            "the scan's render error must propagate: {}",
            err
        );
    }

    /// `append-skip-existing` drops the rows of the existing
    /// partitions before staging (so the seeded bytes remain the
    /// partition's only data), and writes only the missing partitions.
    #[test]
    fn append_skip_existing_drops_rows_targeting_existing_partitions() {
        let staging = tempdir().unwrap();
        let (store, sink) = mode_sink(
            WriteMode::AppendSkipExisting,
            META_DIR,
            vec![
                ("phe".to_string(), "chr1".to_string()),
                ("phe".to_string(), "chr2".to_string()),
            ],
            "run-skip",
            staging.path(),
        );
        let mut sink = sink.expect("append-skip-existing build succeeds");

        let phenotype: Arc<str> = Arc::from("phe");
        let chr1: Arc<str> = Arc::from("chr1");
        let chr2: Arc<str> = Arc::from("chr2");
        // Both cohorts' rows for the skipped partition: dropped before the
        // pivot, so nothing stages for `chrom=chr1`.
        sink.accept([
            input_row("pop1", &phenotype, &chr1),
            input_row("pop2", &phenotype, &chr1),
        ]);
        sink.flush_block().expect("flush the dropped-only block");
        // Both cohorts' rows for the missing partition: one meta record.
        sink.accept([
            input_row("pop1", &phenotype, &chr2),
            input_row("pop2", &phenotype, &chr2),
        ]);
        let counters = sink.finalize().expect("finalize the resume sink");
        assert_eq!(counters.n_meta_records, 1);

        let mut keys = stored_keys(&store);
        keys.sort();
        assert_eq!(
            keys,
            vec![
                STALE_META.to_string(),
                "x/gwas_a_meta_valid/phenotype_id=phe/chrom=chr2/run-skip-part-001.parquet"
                    .to_string(),
                GWAS_LOOKALIKE.to_string(),
            ],
            "the skipped partition keeps its seeded bytes; only chr2 is written"
        );
    }

    /// A failed listing must fail the build, never read as "nothing exists":
    /// an empty set from a failed scan would make `error-if-exists` miss its
    /// conflict and `append-skip-existing` rewrite completed partitions.
    #[test]
    fn a_failed_output_listing_fails_the_build() {
        let staging = tempdir().unwrap();
        let final_dir = tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(crate::test_support::FailingListBackend(
            LocalStorageBackend::new(),
        ));
        let err = MetaSinkBuilder::new(
            staging.path().to_str().unwrap(),
            "run-list",
            "run-list",
            final_dir.path().to_str().unwrap(),
            storage,
            resolver_with(vec!["pop1".to_string(), "pop2".to_string()]),
        )
        .planned_partitions(vec![("phe".to_string(), "chr1".to_string())])
        .build()
        .err()
        .expect("a failed listing must surface, not read as an empty root");
        assert!(
            err.to_string().contains("failed to scan meta output"),
            "{err}"
        );
    }
}
