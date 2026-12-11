//! Inline meta under GWAS `append-skip-existing`.
//!
//! A planned meta `(phenotype_id, chrom)` partition the meta output does not
//! hold must pool every cohort of the run. Prepare sorts each such partition
//! by the cohorts whose GWAS partitions the work manifest leaves to compute:
//!
//! - every cohort: the streaming sink pools them, as a fresh run does;
//! - none, or only some: the streaming sink skips the partition, the scan
//!   computes what the manifest leaves, and once the GWAS output is complete
//!   the partition is replayed from it with every run cohort in the filter.
//!   A cohort that never writes a partition (case-gated, degenerate) then
//!   takes its empty slot as in a clean run, and a pair a SIGTERM left with
//!   some cohorts committed is completed.
//!
//! Under `--meta-require-all-cohorts` a partially computed partition is still
//! refused: replay refuses a listing that misses a cohort, where inline would
//! only drop the variant. Prepare cannot tell a cohort that will write from
//! one that never will (a degenerate pair is found during the scan), so a
//! cohort that never writes a pair makes every such resume refuse it.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use log::info;

use empiroar_runtime::run_metadata::{RunId, RunReport};
use empiroar_storage::{StorageBackend, WorkManifest, WriteMode};

use super::execute::InlineMetaPlan;
use super::GwasConfig;
use crate::meta::inline_observer::{inline_meta_failure, ResumeRemedy};
use crate::meta::replay_driver::ReplayEnd;
use crate::meta::{MetaAnalysisMetadata, MetaCounters, MetaRunContext, MetaRunOutcome};

type Pair = (String, String);

/// What a resume does with the planned meta partitions: the ones the meta
/// output holds, and the ones it replays from the GWAS output.
pub(crate) struct MetaResume {
    existing: BTreeSet<Pair>,
    replay: BTreeSet<Pair>,
    cohorts: Vec<String>,
    gwas_storage: Arc<dyn StorageBackend>,
}

impl MetaResume {
    /// The resume plan, or `None` unless the run resumes under
    /// `append-skip-existing` with a work manifest. Refuses a partially
    /// computed partition under `--meta-require-all-cohorts`, and a replay
    /// the GWAS output schema cannot serve.
    pub(super) fn plan(
        plan: &InlineMetaPlan,
        config: &GwasConfig,
        write_mode: WriteMode,
        work_manifest: Option<&WorkManifest>,
        gwas_storage: &Arc<dyn StorageBackend>,
        cohorts: &[String],
        planned_meta: &[Pair],
    ) -> Result<Option<Self>, Box<dyn Error>> {
        if write_mode != WriteMode::AppendSkipExisting {
            return Ok(None);
        }
        // `None` means the run scanned nothing to skip: every cohort computes.
        let Some(manifest) = work_manifest else {
            return Ok(None);
        };
        let existing: BTreeSet<Pair> = crate::meta::sink_builder::existing_planned_meta_partitions(
            plan.storage.as_ref(),
            &plan.output_dir,
            planned_meta,
        )?
        .into_iter()
        .map(|partition| partition.pair)
        .collect();
        let remaining = RemainingWork::new(manifest);
        let mut replay = BTreeSet::new();
        let mut partial = Vec::new();
        for pair in planned_meta {
            if existing.contains(pair) || replay.contains(pair) {
                continue;
            }
            let (phenotype_id, chrom) = pair;
            let computed = cohorts
                .iter()
                .filter(|sample_set| remaining.computes(sample_set, chrom, phenotype_id))
                .count();
            if computed == cohorts.len() {
                continue;
            }
            if computed > 0 && config.meta_require_all_cohorts {
                partial.push(pair);
            }
            replay.insert(pair.clone());
        }
        refuse_partial_cohorts(&partial)?;
        if !replay.is_empty() {
            refuse_unreplayable_schema(config)?;
        }
        Ok(Some(Self {
            existing,
            replay,
            cohorts: cohorts.to_vec(),
            gwas_storage: Arc::clone(gwas_storage),
        }))
    }

    /// `planned` less the partitions this resume replays.
    pub(super) fn streamed(&self, planned: Vec<Pair>) -> Vec<Pair> {
        planned
            .into_iter()
            .filter(|pair| !self.replay.contains(pair))
            .collect()
    }

    /// The partitions the streaming sink must not write: those the meta
    /// output holds and those this resume replays.
    pub(super) fn skipped(&self) -> Vec<Pair> {
        self.existing.union(&self.replay).cloned().collect()
    }

    /// Replay the partitions this resume owns from the GWAS output, which
    /// must be complete. `None` when there is nothing to replay.
    pub(super) fn replay(
        &self,
        plan: &InlineMetaPlan,
        config: &GwasConfig,
    ) -> Result<Option<MetaReplay>, Box<dyn Error>> {
        if self.replay.is_empty() {
            return Ok(None);
        }
        empiroar_runtime::span_block!("gwas.meta_resume_replay", {
            self.replay_pairs(plan, config)
        })
        .map(Some)
    }

    fn replay_pairs(
        &self,
        plan: &InlineMetaPlan,
        config: &GwasConfig,
    ) -> Result<MetaReplay, Box<dyn Error>> {
        let started = Instant::now();
        info!(
            "Replaying {} inline meta partition(s) from the GWAS output",
            self.replay.len()
        );
        let axis = |pick: fn(&Pair) -> &String| -> Vec<String> {
            self.replay
                .iter()
                .map(pick)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .cloned()
                .collect()
        };
        // A run cohort with no partition in the listing is an empty slot, as
        // in a clean inline run, so the listing's cohort warnings are not
        // kept.
        let listed = crate::meta::ParquetGwasResultsSource::list_for_headline_policy(
            &config.output_path,
            Arc::clone(&self.gwas_storage),
            Some(&self.cohorts),
            false,
            &axis(|(_, chrom)| chrom),
            &axis(|(phenotype_id, _)| phenotype_id),
            config.meta_require_all_cohorts,
        )?;
        let unwanted: Vec<Pair> = listed
            .listed_partitions()
            .iter()
            .filter(|pair| !self.replay.contains(*pair))
            .cloned()
            .collect();
        let source = listed.finish(&unwanted)?;
        let summary = MetaReplay {
            counters: MetaCounters::default(),
            cohorts: source.resolver().cohorts().to_vec(),
            firth_se: source.firth_se_provenance().clone(),
        };
        let staging_run_id = RunId::generate().to_string();
        let sink = plan
            .sink_builder(config, &staging_run_id, Arc::clone(source.resolver()))
            .write_mode(WriteMode::AppendSkipExisting)
            .planned_partitions(self.replay.iter().cloned().collect())
            .build()?;
        finish_replay(
            crate::meta::MetaReplayDriver::new(source, sink),
            summary,
            started,
        )
    }
}

/// The remaining GWAS work by `(sample set, chromosome)`, as phenotype sets,
/// so the pair loop asks each cohort in constant time.
struct RemainingWork<'a>(HashMap<(&'a str, &'a str), HashSet<&'a str>>);

impl<'a> RemainingWork<'a> {
    fn new(manifest: &'a WorkManifest) -> Self {
        Self(
            manifest
                .iter()
                .flat_map(|(sample_set, by_chrom)| {
                    by_chrom.iter().map(move |(chrom, phenotypes)| {
                        (
                            (sample_set.as_str(), chrom.as_str()),
                            phenotypes.iter().map(String::as_str).collect(),
                        )
                    })
                })
                .collect(),
        )
    }

    /// Whether the GWAS skip manifest will compute this cohort's partition.
    /// An absent entry is a partition that already exists and is skipped,
    /// so its cohort contributes no rows to inline meta.
    fn computes(&self, sample_set: &str, chrom: &str, phenotype_id: &str) -> bool {
        self.0
            .get(&(sample_set, chrom))
            .is_some_and(|phenotypes| phenotypes.contains(phenotype_id))
    }
}

/// Drive a replay and fold its outcome into `summary`.
///
/// Replay commits nothing per partition. A cancel, or a failed group
/// whose staged rows could not be discarded, aborts the sink and rolls every
/// replayed partition back; the driver reports a cancel, which stays
/// [`Cancelled`]. On any other failure the driver finalizes, so the groups
/// that completed stay published, and the error is a [`ReplayFailed`]
/// carrying their counters for the failed sidecar.
///
/// [`Cancelled`]: empiroar_core::cancel::Cancelled
fn finish_replay(
    driver: crate::meta::MetaReplayDriver,
    mut summary: MetaReplay,
    started: Instant,
) -> Result<MetaReplay, Box<dyn Error>> {
    let (outcome, ended) = driver.run_to_end();
    summary.counters = outcome.counters;
    info!(
        "Replayed {} inline meta record(s) in {:.2?}",
        summary.counters.n_meta_records,
        started.elapsed()
    );
    match (outcome.error_message, ended) {
        (None, _) => Ok(summary),
        (Some(_), ReplayEnd::Cancelled) => Err(Box::new(empiroar_core::cancel::Cancelled)),
        (Some(error_message), _) => Err(Box::new(ReplayFailed {
            replay: summary,
            message: inline_meta_failure(
                format!("replaying from the GWAS output failed: {error_message}"),
                ResumeRemedy::FinishMeta,
            ),
        })),
    }
}

/// What a resume's meta replay wrote and read: its counters and the cohorts
/// and Firth SE sources the replay source resolved.
#[derive(Debug, Clone)]
pub(crate) struct MetaReplay {
    counters: MetaCounters,
    cohorts: Vec<String>,
    firth_se: crate::meta::FirthSeProvenance,
}

impl MetaReplay {
    /// The replay's resolved cohorts (when the context has none yet) and
    /// Firth SE sources, on the run's meta context.
    fn annotate(&self, context: &mut MetaRunContext) {
        if context.cohorts.is_empty() {
            context.cohorts = self.cohorts.clone();
        }
        context.firth_se = self.firth_se.clone();
    }
}

/// A meta replay that failed after some groups were published.
#[derive(Debug)]
pub(crate) struct ReplayFailed {
    replay: MetaReplay,
    message: String,
}

impl fmt::Display for ReplayFailed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for ReplayFailed {}

/// `error`, with `streamed` added to a failed replay's counters, so the
/// failed sidecar counts the partitions the scan published too.
pub(super) fn count_streamed(mut error: Box<dyn Error>, streamed: &MetaCounters) -> Box<dyn Error> {
    if let Some(failed) = error.downcast_mut::<ReplayFailed>() {
        failed.replay.counters.merge_from(streamed);
    }
    error
}

/// The inline meta report of a run that ended `Ok`: the streaming
/// worker's outcome, when the run scanned, plus the resume's replay. Logs
/// the merged counters and their warnings.
pub(super) fn inline_meta_report(
    mut context: MetaRunContext,
    streamed: Option<MetaRunOutcome>,
    replay: Option<MetaReplay>,
) -> RunReport<MetaAnalysisMetadata> {
    let mut outcome = streamed.unwrap_or_default();
    if let Some(replay) = replay {
        replay.annotate(&mut context);
        outcome.counters.merge_from(&replay.counters);
    }
    log_counters(&outcome.counters);
    context.report(outcome)
}

fn log_counters(counters: &MetaCounters) {
    info!(
        "Inline meta-analysis: {} records emitted; skipped_min_cohorts={} excluded_low_mcc={} dropped_min_mcc={} dropped_min_mac={} dropped_regression_type={} unrecognized_regression_type={} dropped_no_usable_se={} dropped_fisher_se_from_p={} dropped_saturated_fisher_exact={} dropped_no_allele={}",
        counters.n_meta_records,
        counters.n_skipped_min_cohorts,
        counters.n_excluded_low_mcc,
        counters.n_dropped_min_mcc,
        counters.n_dropped_min_mac,
        counters.n_dropped_regression_type,
        counters.n_unrecognized_regression_type,
        counters.n_dropped_no_usable_se,
        counters.n_dropped_fisher_se_from_p,
        counters.n_dropped_saturated_fisher_exact,
        counters.n_dropped_no_allele,
    );
    counters.warn_if_duplicate_cohort_divergent();
    counters.warn_if_allele_mismatch();
    counters.warn_if_dropped_no_allele();
}

/// The inline meta payload of a run that failed with `error`. A failed
/// replay records what its completed groups, and the scan before it, wrote.
pub(super) fn failed_inline_meta_payload(
    mut context: MetaRunContext,
    error: &(dyn Error + 'static),
) -> MetaAnalysisMetadata {
    match error.downcast_ref::<ReplayFailed>() {
        Some(failed) => {
            failed.replay.annotate(&mut context);
            context.payload(MetaRunOutcome::failed(
                failed.replay.counters.clone(),
                failed.message.clone(),
            ))
        }
        None => context.without_results(),
    }
}

/// Whether a resume can replay inline meta from this run's GWAS output:
/// its `--output-schema` keeps every column replay reads.
pub(super) fn replay_supported(config: &GwasConfig) -> bool {
    columns_replay_lacks(config).is_empty()
}

fn columns_replay_lacks(config: &GwasConfig) -> Vec<&'static str> {
    let Some(written) = config.output_schema.recorded_columns() else {
        return Vec::new();
    };
    crate::meta::parquet_source::META_PROJECTION_COLUMNS
        .iter()
        .chain(crate::meta::parquet_source::OPTIONAL_HEADLINE_COLUMNS)
        .filter(|column| !written.iter().any(|name| name == *column))
        .copied()
        .collect()
}

fn refuse_unreplayable_schema(config: &GwasConfig) -> Result<(), Box<dyn Error>> {
    let missing = columns_replay_lacks(config);
    if missing.is_empty() {
        return Ok(());
    }
    Err(format!(
        "inline meta under append-skip-existing must replay meta partitions from the GWAS \
         output, but --output-schema omits {}, which meta replay reads. Rerun with \
         --write-mode overwrite, or run standalone `empiroar meta` over a GWAS output that \
         keeps those columns",
        missing.join(", ")
    )
    .into())
}

fn refuse_partial_cohorts(partial: &[&Pair]) -> Result<(), Box<dyn Error>> {
    if partial.is_empty() {
        return Ok(());
    }
    let keys: Vec<String> = partial
        .iter()
        .take(3)
        .map(|(phenotype_id, chrom)| format!("phenotype_id={phenotype_id}/chrom={chrom}"))
        .collect();
    log::error!(
        "Cannot write inline meta: {} planned meta partition(s) would pool only the cohorts \
         this GWAS resume recomputes (append-skip-existing, --meta-require-all-cohorts)",
        partial.len()
    );
    for key in &keys {
        log::error!("  - {key}");
    }
    if partial.len() > 3 {
        log::error!("  ... and {} more", partial.len() - 3);
    }
    Err(format!(
        "inline meta under append-skip-existing with --meta-require-all-cohorts would build {} \
         meta partition(s) from a cohort subset: {} (this GWAS resume skips some cohorts' \
         existing partitions, and a replay cannot require a cohort that may never write; a \
         sample set that never writes the pair, such as a case-gated or degenerate one, makes \
         every such resume refuse it). Rerun `empiroar gwas` without --meta-output-dir, or run \
         standalone `empiroar meta --gwas-output <gwas-output>` over the completed GWAS output \
         instead",
        partial.len(),
        keys.join(", ")
    )
    .into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::RegressionType;
    use crate::meta::input_row::MetaInputRow;
    use crate::meta::replay_driver::MetaSource;
    use crate::meta::{MetaReplayDriver, MetaSink};

    /// Stages one pooled `(phe, chr1)` group, then ends as `ending` says.
    struct OneGroupThen {
        ending: fn() -> Box<dyn Error>,
    }

    impl MetaSource for OneGroupThen {
        fn drive(self: Box<Self>, sink: &mut MetaSink) -> Result<(), Box<dyn Error>> {
            let phe: Arc<str> = Arc::from("phe");
            let chr: Arc<str> = Arc::from("chr1");
            let row = |sample_set: &'static str, beta: f32| MetaInputRow {
                sample_set_id: sample_set,
                variant_id: "chr1:10:A:G",
                phenotype_id: &phe,
                chrom: &chr,
                position: 10,
                beta: Some(beta),
                standard_error: Some(0.05),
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
            };
            sink.accept([row("pop1", 0.1), row("pop2", 0.2)]);
            sink.flush_block()?;
            Err((self.ending)())
        }
    }

    fn parquet_count(root: &std::path::Path) -> usize {
        let mut count = 0;
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|ext| ext == "parquet") {
                    count += 1;
                }
            }
        }
        count
    }

    /// Replay `source` into a fresh meta output under `dir`; returns the
    /// result and the output root.
    fn replay_into(
        dir: &std::path::Path,
        source: OneGroupThen,
    ) -> (Result<MetaReplay, Box<dyn Error>>, std::path::PathBuf) {
        let output = dir.join("meta");
        let staging = dir.join("staging");
        let resolver = Arc::new(crate::meta::CohortResolver::new(vec![
            "pop1".to_string(),
            "pop2".to_string(),
        ]));
        let sink = crate::meta::MetaSinkBuilder::new(
            staging.to_str().unwrap(),
            "replay-stage",
            "replay-run",
            output.to_str().unwrap(),
            Arc::new(empiroar_storage::LocalStorageBackend::new()),
            resolver,
        )
        .min_cohort_mcc(0)
        .write_mode(WriteMode::AppendSkipExisting)
        .planned_partitions(vec![("phe".to_string(), "chr1".to_string())])
        .build()
        .unwrap();
        let summary = MetaReplay {
            counters: MetaCounters::default(),
            cohorts: vec!["pop1".to_string(), "pop2".to_string()],
            firth_se: crate::meta::FirthSeProvenance::default(),
        };
        let driver = MetaReplayDriver::with_source(Box::new(source), sink);
        (finish_replay(driver, summary, Instant::now()), output)
    }

    /// A cancel reaches the caller as `Cancelled`, and the staged group is
    /// rolled back, not published.
    #[test]
    fn a_cancelled_replay_stays_typed_and_publishes_nothing() {
        let temp = tempfile::tempdir().unwrap();
        let (result, output) = replay_into(
            temp.path(),
            OneGroupThen {
                ending: || Box::new(empiroar_core::cancel::Cancelled),
            },
        );
        let error = result.expect_err("a cancelled replay");
        assert!(error.is::<empiroar_core::cancel::Cancelled>(), "{error}");
        assert_eq!(parquet_count(&output), 0);
    }

    /// Any other failure finalizes: the group that completed stays published,
    /// and the error carries its counters for the failed sidecar.
    #[test]
    fn a_failed_replay_keeps_its_completed_groups_and_counts_them() {
        let temp = tempfile::tempdir().unwrap();
        let (result, output) = replay_into(
            temp.path(),
            OneGroupThen {
                ending: || "simulated replay failure".into(),
            },
        );
        let error = result.expect_err("a failed replay");
        let failed = error
            .downcast_ref::<ReplayFailed>()
            .unwrap_or_else(|| panic!("a typed replay failure: {error}"));
        assert!(
            failed.message.contains("simulated replay failure"),
            "{error}"
        );
        assert_eq!(failed.replay.counters.n_meta_records, 1);
        assert_eq!(
            parquet_count(&output.join("phenotype_id=phe/chrom=chr1")),
            1
        );
        let payload = failed_inline_meta_payload(
            crate::meta::MetaRunContext {
                method: crate::meta::IVW_FE_METHOD_DESCRIPTOR,
                cohorts: Vec::new(),
                min_cohorts: 2,
                require_all_cohorts: false,
                firth_se: crate::meta::FirthSeProvenance::default(),
                min_cohort_mcc: 0,
                min_mcc: 0,
                min_mac: 0,
                regression_types: String::new(),
                warnings: Vec::new(),
            },
            error.as_ref(),
        );
        assert_eq!(payload.n_meta_records, 1);
        assert_eq!(payload.cohorts, ["pop1", "pop2"]);
        assert!(payload
            .error_message
            .as_deref()
            .is_some_and(|message| message.contains("simulated replay failure")));
    }
}
