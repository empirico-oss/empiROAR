//! Genome-wide stepwise-conditional loci orchestrator.
//!
//! Discovers independent association loci from an existing GWAS Parquet output
//! (per chromosome, for a single sample-set/phenotype target), then runs the
//! existing stepwise-conditional decomposition inside each locus. All loci are
//! streamed into one hive-partitioned per-round Parquet dataset
//! (`per_round/sample_set_id=<id>/condition_num=<n>/part-*.parquet`) and one
//! summary Parquet file (`summary/sample_set_id=<id>/part-00000000.parquet`),
//! both keyed inside by the `locus_id` column. The full locus catalog plus run
//! parameters are recorded in a JSONL metadata envelope.

use std::error::Error;
use std::time::Instant;

use log::{info, warn};

use empiroar_runtime::run_metadata::{RunReport, RunSession};
use empiroar_storage::{partition_columns, UnsupportedWriteMode, WriteMode, WriteModeSupport};

use crate::conditional::{
    run_region_core, ConditionalOutputLayout, PartitionedPerRoundWriter, PartitionedSummaryWriter,
    PerRoundRow, PerRoundSink, RegionRoundParams, StopReason,
};
use crate::conditional_loci::discovery::{
    discover_loci, DiscoveryParams, LocusRegion, LocusStrategy,
};
use crate::conditional_loci::metadata::{
    conditional_loci_payload, ConditionalLociMetadata, LocusMetadata, CONDITIONAL_LOCI_RUN,
};
use crate::run::GwasConfig;

/// Configuration for a genome-wide stepwise-conditional loci run.
#[derive(Debug, Clone)]
pub struct ConditionalLociConfig {
    /// Base GWAS configuration. `regional_analyses`, `conditioning_covariates`,
    /// and `return_results_in_memory` are managed per round by the engine.
    pub base: GwasConfig,
    /// Existing GWAS Parquet output root used for locus discovery.
    pub gwas_output: String,
    /// Resolved single sample set id (the discovery/target partition).
    pub sample_set_id: String,
    /// Resolved single phenotype id (the discovery/target partition).
    pub phenotype_id: String,
    /// Restrict discovery + conditioning to these chromosomes (all when empty).
    pub target_chromosomes: Vec<String>,
    /// Locus-shaping strategy.
    pub strategy: LocusStrategy,
    /// Half-window (base pairs) opened on each side of a lead.
    pub buffer_bp: u32,
    /// Adaptive only: extend a boundary while a significant variant is within
    /// this gap of it.
    pub extend_gap_bp: u32,
    /// Adaptive only: hard cap on locus span (base pairs).
    pub max_locus_span_bp: u32,
    /// Keep variants with `p_value <= locus_p_threshold` during discovery.
    pub locus_p_threshold: f64,
    /// Stop conditioning once the round's lead p-value exceeds this threshold.
    pub p_stop_threshold: f64,
    /// Maximum conditioning rounds per locus (round 0 included).
    pub max_rounds: usize,
    /// Label every locus variant with its LD `R2` to the round's lead.
    pub label_ld: bool,
    /// Optional label prefixed onto every `locus_id` and used in output names.
    pub region_label: Option<String>,
    /// Output directory root for the combined parquet, summary parquet, and
    /// metadata.
    pub output_dir: String,
}

/// Boundary provenance the CLI or Python caller captured.
#[derive(Debug, Clone)]
pub struct ConditionalLociProvenance {
    pub explicit: std::collections::BTreeSet<String>,
    pub source: empiroar_runtime::parameter_report::ParameterSource,
    pub threads_explicit: bool,
    pub output_schema_allow_partial: bool,
    /// Raw `--variant-list` string. Absent on a
    /// constructed config.
    pub variant_list_source: Option<String>,
}

impl ConditionalLociProvenance {
    pub fn from_config() -> Self {
        Self {
            explicit: std::collections::BTreeSet::new(),
            source: empiroar_runtime::parameter_report::ParameterSource::Cli,
            threads_explicit: false,
            output_schema_allow_partial: false,
            variant_list_source: None,
        }
    }
}

impl Default for ConditionalLociProvenance {
    fn default() -> Self {
        Self::from_config()
    }
}

/// Outcome of a conditional-loci run.
#[derive(Debug, Default)]
pub struct ConditionalLociOutcome {
    /// Run id used for this run (the caller's, or a freshly generated one).
    pub run_id: String,
    /// Resolved run-artifact root:
    /// `{output_dir}/conditional_loci/{label}_{phenotype}_{sample_set}_{run_id}`.
    /// The `per_round/` and `summary/` datasets and the metadata JSONL
    /// (`metadata/conditional_loci_run__{run_id}.jsonl`) live under this root.
    pub run_root: String,
    /// Discovered loci, in genome order.
    pub loci: Vec<LocusRegion>,
    /// Total conditioning rounds executed across all loci.
    pub total_rounds: usize,
    /// Hive-partitioned per-round parquet dataset root (None if nothing was
    /// written).
    pub per_round_parquet_path: Option<String>,
    /// Hive-partitioned summary parquet dataset root (None if nothing was
    /// written).
    pub summary_parquet_path: Option<String>,
    /// Metadata JSONL path.
    pub metadata_path: Option<String>,
}

/// Per-round sink that streams one locus's rounds into the shared
/// hive-partitioned dataset. Each round is written as a standalone part file at
/// `sample_set_id=<id>/condition_num=<round>/part-<locus_idx>.parquet`, so
/// nothing accumulates in memory across rounds or loci.
struct LocusPerRoundSink<'a> {
    writer: &'a mut PartitionedPerRoundWriter,
    locus_idx: usize,
}

impl PerRoundSink for LocusPerRoundSink<'_> {
    fn on_round(&mut self, round: usize, rows: &[PerRoundRow]) -> Result<(), Box<dyn Error>> {
        self.writer.write_round(self.locus_idx, round, rows)
    }
}

/// Reconcile the per-round and summary dataset roots with `write_mode` before
/// any part file is written, mirroring the preflight guard the main GWAS path
/// applies at `run::execute_gwas_analysis`. Both datasets are keyed on the
/// run's fixed `sample_set_id` partition, so the check and clear are scoped to
/// that partition prefix under each root:
///
/// - [`WriteMode::ErrorIfExists`] (default): error if either dataset already
///   holds a part file under `sample_set_id=<id>/`, so a re-run into a
///   populated root fails loudly instead of silently mixing two runs.
/// - [`WriteMode::Overwrite`]: remove the `sample_set_id=<id>/` prefix under
///   each root, so a re-run that discovers fewer loci cannot leave stale
///   `part-<old_idx>.parquet` files behind to be picked up by a dataset scan.
///
/// `write_mode` has been admitted, so it is never `append-skip-existing`:
/// part files are locus-index keyed and have no unit to skip.
///
/// `layout` must be keyed off the output path so a local output is cleared with
/// a local backend even when discovery read from an object store, and so the
/// scoped partition prefixes are joined URI-safely for a remote root.
fn prepare_conditional_loci_output(
    write_mode: WriteMode,
    layout: &ConditionalOutputLayout,
    per_round_root: &str,
    summary_root: &str,
    sample_set_id: &str,
) -> Result<(), Box<dyn Error>> {
    let storage = layout.storage();
    let roots = [("per-round", per_round_root), ("summary", summary_root)];

    if write_mode == WriteMode::Overwrite {
        for (_label, root) in roots {
            let scoped = layout.sample_set_partition(root, sample_set_id)?;
            storage
                .remove_dir_all(&scoped)
                .map_err(|e| -> Box<dyn Error> { e.to_string().into() })?;
        }
        return Ok(());
    }
    let mut conflicts: Vec<String> = Vec::new();
    for (label, root) in roots {
        if sample_set_partition_populated(root, sample_set_id, storage.as_ref())? {
            let scoped = layout.sample_set_partition(root, sample_set_id)?;
            conflicts.push(format!("{label} dataset ({scoped})"));
        }
    }
    if conflicts.is_empty() {
        return Ok(());
    }
    log::error!(
        "Cannot write conditional-loci output: {} existing dataset(s) for \
         sample_set={sample_set_id} (error-if-exists mode)",
        conflicts.len()
    );
    for conflict in &conflicts {
        log::error!("  - {conflict}");
    }
    Err(format!(
        "Conditional-loci output already exists for sample_set={sample_set_id} \
         (error-if-exists mode): {}. Use --write-mode overwrite to replace it.",
        conflicts.join(", ")
    )
    .into())
}

/// Whether the `sample_set_id=<id>` partition under `root` already holds a
/// parquet part file. Scans `root` by its leading `sample_set_id` column (the
/// only partition shared by both the per-round and summary datasets) and
/// checks for the run's key, so files under deeper `condition_num=<n>/`
/// sub-partitions are detected too.
///
/// # Errors
///
/// Returns an error if the listing fails. A failed listing must not read as
/// "not populated": that would let error-if-exists mix a re-run into a
/// populated root.
fn sample_set_partition_populated(
    root: &str,
    sample_set_id: &str,
    storage: &dyn empiroar_storage::StorageBackend,
) -> Result<bool, Box<dyn Error>> {
    let existing = empiroar_storage::scan_existing_partitions_with_storage(
        root.trim_end_matches('/'),
        &[partition_columns::SAMPLE_SET_ID.to_string()],
        storage,
    )
    .map_err(|e| -> Box<dyn Error> { e })?;
    let key = format!("{}={sample_set_id}", partition_columns::SAMPLE_SET_ID);
    Ok(existing.contains(&key))
}

/// Admit `mode` for a `gwas-conditional-loci` run. Part files are keyed by
/// locus index, so there is no unit to skip. Does no I/O, so the CLI admits
/// with it before resolving any input file, and the runner admits again for
/// library callers.
pub fn admit_gwas_conditional_loci_write_mode(
    mode: WriteMode,
) -> Result<WriteMode, UnsupportedWriteMode> {
    Ok(WriteModeSupport {
        overwrite: true,
        append_skip_existing: false,
    }
    .admit((), mode, "gwas-conditional-loci", "a conditional-loci run")?
    .mode())
}

/// Run the genome-wide stepwise-conditional loci analysis.
///
/// The run id comes from `config.base.annotations` (generated when absent) and
/// names the run root. `append-skip-existing` is refused
/// ([`admit_gwas_conditional_loci_write_mode`]) before the session starts or
/// discovery reads anything. The sidecar under the run root is checked
/// against the admitted mode before discovery.
pub fn run_gwas_conditional_loci(
    config: ConditionalLociConfig,
) -> Result<ConditionalLociOutcome, Box<dyn Error>> {
    run_gwas_conditional_loci_with_provenance(config, ConditionalLociProvenance::from_config())
}

/// [`run_gwas_conditional_loci`] with the boundary occurrence set.
///
/// One report is logged, after the session id is known and before discovery.
/// Inner in-memory GWAS rounds do not log.
pub fn run_gwas_conditional_loci_with_provenance(
    config: ConditionalLociConfig,
    provenance: ConditionalLociProvenance,
) -> Result<ConditionalLociOutcome, Box<dyn Error>> {
    if config.max_rounds == 0 {
        return Err("max_rounds must be at least 1".into());
    }
    config
        .base
        .validate_stepwise_base("gwas-conditional-loci")?;
    config
        .base
        .output_schema
        .require_all("gwas-conditional-loci")
        .map_err(|error| -> Box<dyn Error> { error.to_string().into() })?;
    let write_mode = admit_gwas_conditional_loci_write_mode(config.base.write_mode)?;

    let report = crate::conditional_loci::parameter_report::parameter_report_for(
        &config,
        &provenance.explicit,
        provenance.source,
        provenance.threads_explicit,
        provenance.output_schema_allow_partial,
        provenance.variant_list_source.as_deref(),
    )
    .map_err(|error| format!("gwas-conditional-loci parameter report: {error}"))?;

    let mut annotations = config.base.annotations.clone();
    let run_id = annotations.resolve_run_id();
    annotations.run_id = Some(run_id.clone());

    // The output layout's backend consumes the accepted storage policy —
    // a remote root acquires its runtime lazily before the store is
    // constructed, like every other remote creation of this run; a local
    // root never consults the owner.
    let output_storage = empiroar_storage::create_storage_backend(&config.output_dir)
        .map_err(|e| -> Box<dyn Error> { e.to_string().into() })?;
    let layout = ConditionalOutputLayout::new(&config.output_dir, output_storage);
    let run_root = loci_run_root(&layout, &config, run_id.as_str());

    let opened = RunSession::start(
        layout.storage(),
        CONDITIONAL_LOCI_RUN,
        annotations,
        run_root,
        write_mode,
    );
    let session = match opened {
        Ok(session) => session,
        Err(error) => {
            report.log("gwas-conditional-loci", Some(run_id.as_str()));
            return Err(error.into());
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("gwas-conditional-loci", Some(session.run_id().as_str()));
    session.run(
        |session| run_gwas_conditional_loci_body(&config, &layout, write_mode, session),
        || conditional_loci_payload(&config, Vec::new(), None, None),
    )
}

fn run_gwas_conditional_loci_body(
    config: &ConditionalLociConfig,
    layout: &ConditionalOutputLayout,
    write_mode: WriteMode,
    session: &RunSession,
) -> Result<(ConditionalLociOutcome, RunReport<ConditionalLociMetadata>), Box<dyn Error>> {
    let run_id = session.run_id().as_str();
    let run_root = session.output_root();

    // Backend for reading the prior GWAS output during discovery. This is
    // keyed off `gwas_output`'s scheme (e.g. object store for `gs://`),
    // which can differ from the output scheme, so it must not be reused
    // for writes. A remote root consumes the accepted policy, like the
    // output root; a local root never consults the owner.
    let discovery_storage = empiroar_storage::create_storage_backend(&config.gwas_output)
        .map_err(|e| -> Box<dyn Error> { e.to_string().into() })?;
    let discovery_params = DiscoveryParams {
        strategy: config.strategy,
        buffer_bp: config.buffer_bp,
        extend_gap_bp: config.extend_gap_bp,
        max_locus_span_bp: config.max_locus_span_bp,
        locus_p_threshold: config.locus_p_threshold,
        region_label: config.region_label.clone(),
    };
    let loci = discover_loci(
        &config.gwas_output,
        discovery_storage.as_ref(),
        &config.sample_set_id,
        &config.phenotype_id,
        &config.target_chromosomes,
        &discovery_params,
    )?;
    let grown_loci = loci.iter().filter(|l| l.shape.adaptively_grew()).count();
    let total_extensions: usize = loci.iter().map(|l| l.shape.extension_steps).sum();
    let merged_loci = loci
        .iter()
        .filter(|l| l.shape.merged_window_count > 1)
        .count();
    info!(
        "Discovered {} loci ({} strategy) for sample_set={} phenotype={} \
         [{} adaptively grown ({} total extension steps), {} formed by overlap-merge]",
        loci.len(),
        config.strategy.label(),
        config.sample_set_id,
        config.phenotype_id,
        grown_loci,
        total_extensions,
        merged_loci,
    );

    // Layout for every written artifact: the two parquet datasets, the metadata
    // envelope, and the write-mode guard's scoped prefixes. Keyed off
    // `output_dir`, whose scheme may differ from the discovery source
    // (`gwas_output`); a local output must receive a local backend even when
    // discovery read from an object store.
    let per_round_root = layout.loci_per_round_root(run_root);
    let summary_root = layout.loci_summary_root(run_root);

    info!("Conditional-loci write mode: {write_mode}");

    // Reconcile the output roots with the requested write mode before any part
    // file (or the genotype repository) is touched: error fast on
    // error-if-exists, clear stale part files on overwrite. Deferring this to
    // after the (expensive) genotype open would let an error-if-exists conflict
    // waste that work.
    prepare_conditional_loci_output(
        write_mode,
        layout,
        &per_round_root,
        &summary_root,
        &config.sample_set_id,
    )?;

    // Open the genotype repository once to capture the dataset sample order
    // (used to align conditioning dosages), to load region genotypes for LD,
    // and to serve every locus's every round of GWAS. The LOCO offset cache is
    // shared just as widely: which offsets a round needs does not depend on the
    // locus or the round.
    let repo = crate::run::open_genotype_repository(
        &config.base.genetic_data_path,
        config.base.block_size,
    )?;
    let dataset_sample_ids = repo.metadata.sample_ids.clone();
    let handles = crate::run::SharedRunHandles {
        genotype_repository: Some(repo),
        ..Default::default()
    };

    let round_params_base =
        RegionRoundParams::new(config.p_stop_threshold, config.max_rounds, config.label_ld);
    let total_loci = loci.len();

    let mut per_round_writer =
        PartitionedPerRoundWriter::new(layout, &per_round_root, &config.sample_set_id)?;
    let mut summary_writer =
        PartitionedSummaryWriter::new(layout, &summary_root, &config.sample_set_id)?;

    let mut total_rounds = 0usize;
    let mut locus_metadata: Vec<LocusMetadata> = Vec::with_capacity(loci.len());
    let mut wrote_any_rows = false;

    for (locus_idx, locus) in loci.iter().enumerate() {
        if empiroar_core::cancel::is_cancelled() {
            return Err(cancelled_after_finalizing(summary_writer));
        }
        let started = Instant::now();
        info!(
            "Starting locus {}/{} {} ({}:{}-{}, span={} bp, anchor={} p={:.3e}, {} significant variants)",
            locus_idx + 1,
            total_loci,
            locus.locus_id,
            locus.interval.chromosome,
            locus.interval.start_pos,
            locus.interval.end_pos,
            locus
                .interval
                .end_pos
                .saturating_sub(locus.interval.start_pos),
            locus.lead_variant,
            locus.lead_p_value,
            locus.n_significant,
        );
        // The locus lead is the discovery anchor: track its p-value decay in
        // the summary alongside any independently-selected leads.
        let variants_of_interest = vec![locus.lead_variant.clone()];
        let locus_run_id = format!("{run_id}-{}", locus.locus_id);

        // Attribute this locus's interleaved per-round logs to it.
        let round_params = RegionRoundParams {
            log_context: Some(format!(
                "locus {}/{} {}",
                locus_idx + 1,
                total_loci,
                locus.locus_id
            )),
            ..round_params_base.clone()
        };

        // Stream this locus's rounds straight into the shared hive-partitioned
        // dataset: one part file per (locus, round) under the round's partition
        // dir, written the moment each round completes. `run_region_core`
        // retains no per-round rows, so peak memory is a single round's rows for
        // this locus regardless of the region's size or how many rounds run; no
        // cross-round or cross-locus accumulation occurs. Rows are stamped with
        // `sample_set_id`/`locus_id` at construction inside the core, so no
        // post-hoc mutation pass is needed.
        let mut data = {
            let mut sink = LocusPerRoundSink {
                writer: &mut per_round_writer,
                locus_idx,
            };
            run_region_core(
                &config.base,
                &handles,
                &dataset_sample_ids,
                &locus.interval,
                Some(locus.lead_variant.as_str()),
                &config.phenotype_id,
                &variants_of_interest,
                &round_params,
                &locus_run_id,
                &config.sample_set_id,
                &locus.locus_id,
                &mut sink,
            )?
        };

        if empiroar_core::cancel::is_cancelled() {
            return Err(cancelled_after_finalizing(summary_writer));
        }

        // The summary is small (tracked leads + VOIs x rounds); stamp its
        // identity keys and append it as one row group per locus.
        for row in data.summary.rows.iter_mut() {
            row.sample_set_id = config.sample_set_id.clone();
            row.locus_id = locus.locus_id.clone();
        }
        summary_writer.append_rows(&data.summary.rows)?;
        if per_round_writer.wrote_any() || !data.summary.rows.is_empty() {
            wrote_any_rows = true;
        }

        total_rounds += data.rounds_run;
        let elapsed = started.elapsed().as_secs_f64();
        let residual = data
            .residual_min_p_value
            .map(|p| format!("{p:.3e}"))
            .unwrap_or_else(|| "n/a".to_string());
        info!(
            "Finished locus {}/{} {} ({}:{}-{}): {} rounds in {:.2}s, {} independent lead(s) [{}]; \
             stopped on {} (residual min p={}); cumulative {} rounds across {} loci",
            locus_idx + 1,
            total_loci,
            locus.locus_id,
            locus.interval.chromosome,
            locus.interval.start_pos,
            locus.interval.end_pos,
            data.rounds_run,
            elapsed,
            data.selected_leads.len(),
            data.selected_leads.join(", "),
            data.stop_reason.label(),
            residual,
            total_rounds,
            locus_idx + 1,
        );
        match data.stop_reason {
            StopReason::PStopThreshold if data.rounds_run == 0 => {
                info!(
                    "Locus {} recorded an unconditioned residual (no lead cleared p_stop={:.3e})",
                    locus.locus_id, config.p_stop_threshold
                );
            }
            StopReason::NoResults | StopReason::NoEligibleLead => {
                warn!(
                    "Locus {} produced no association rows to condition on ({})",
                    locus.locus_id,
                    data.stop_reason.label()
                );
            }
            _ if data.rounds_run == 0 && data.summary.rows.is_empty() => {
                warn!(
                    "Locus {} produced no conditioning rounds (no lead cleared p_stop={:.3e})",
                    locus.locus_id, config.p_stop_threshold
                );
            }
            _ => {}
        }

        locus_metadata.push(LocusMetadata {
            locus_id: locus.locus_id.clone(),
            chrom: locus.interval.chromosome.clone(),
            start: locus.interval.start_pos,
            end: locus.interval.end_pos,
            lead_variant: locus.lead_variant.clone(),
            lead_p_value: locus.lead_p_value,
            n_significant: locus.n_significant,
            n_rounds_run: data.rounds_run,
            selected_leads: data.selected_leads.clone(),
            stop_reason: data.stop_reason.label().to_string(),
            residual_min_p_value: data.residual_min_p_value,
            processing_seconds: elapsed,
            floor_span_bp: locus.shape.floor_span_bp,
            grown_span_bp: locus.shape.grown_span_bp,
            adaptive_extension_steps: locus.shape.extension_steps,
            merged_window_count: locus.shape.merged_window_count,
        });
    }

    summary_writer.finish()?;
    let wrote_per_round = per_round_writer.wrote_any();
    empiroar_core::cancel::check_cancelled()?;

    let per_round_parquet_path =
        (wrote_any_rows && wrote_per_round).then(|| per_round_root.clone());
    let summary_parquet_path = wrote_any_rows.then(|| summary_root.clone());

    let payload = conditional_loci_payload(
        config,
        locus_metadata,
        per_round_parquet_path.clone(),
        summary_parquet_path.clone(),
    );
    let outcome = ConditionalLociOutcome {
        run_id: run_id.to_string(),
        run_root: run_root.to_string(),
        loci,
        total_rounds,
        per_round_parquet_path,
        summary_parquet_path,
        metadata_path: Some(session.sidecar_path()),
    };
    Ok((outcome, RunReport::ok(payload)))
}

/// Finalize the summary written so far (best effort) and return
/// [`empiroar_core::cancel::Cancelled`].
fn cancelled_after_finalizing(summary_writer: PartitionedSummaryWriter) -> Box<dyn Error> {
    if let Err(finish_err) = summary_writer.finish() {
        warn!("Failed to finalize conditional-loci summary after cancel: {finish_err}");
    }
    Box::new(empiroar_core::cancel::Cancelled)
}

/// Root holding this run's combined outputs. A thin adapter that reads the
/// naming pieces off the config; the layout owns the shape.
fn loci_run_root(
    layout: &ConditionalOutputLayout,
    config: &ConditionalLociConfig,
    run_id: &str,
) -> String {
    layout.loci_run_root(
        config.region_label.as_deref().unwrap_or("loci"),
        &config.phenotype_id,
        &config.sample_set_id,
        run_id,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_default_output_schema_before_session() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("out");
        let mut base = crate::test_support::minimal_gwas_config(output.to_str().unwrap());
        base.output_schema =
            crate::results_repo::GwasOutputSchema::try_from_names_allowing_partial(&[
                "genetic_entity_id".to_string(),
                "position".to_string(),
                "p_value".to_string(),
            ])
            .unwrap();
        let config = ConditionalLociConfig {
            base,
            gwas_output: output.to_str().unwrap().to_string(),
            sample_set_id: "cohort".to_string(),
            phenotype_id: "trait".to_string(),
            target_chromosomes: Vec::new(),
            strategy: LocusStrategy::FixedMerge,
            buffer_bp: 250_000,
            extend_gap_bp: 0,
            max_locus_span_bp: 10_000_000,
            locus_p_threshold: 5e-8,
            p_stop_threshold: 5e-8,
            max_rounds: 2,
            label_ld: false,
            region_label: None,
            output_dir: output.to_str().unwrap().to_string(),
        };

        let err = run_gwas_conditional_loci(config).expect_err("a subset schema is refused");
        let message = err.to_string();
        assert!(
            message.contains("gwas-conditional-loci") && message.contains("--output-schema"),
            "{message}"
        );
        assert!(
            !output.join("metadata").exists(),
            "refusal happens before the session opens"
        );
    }

    use empiroar_storage::{InMemoryStorageBackend, StorageBackend};
    use std::sync::Arc;

    const SAMPLE_SET: &str = "cohortA";

    /// The write-mode preflight is exercised against a **remote-shaped** root.
    /// It reaches object storage through `StorageBackend` either way, but only a
    /// remote root proves the scoped `sample_set_id=` prefixes are joined
    /// URI-safely: a `PathBuf::join` would turn `gs://bucket/...` into a
    /// relative local path and the guard would then check — and `overwrite`
    /// would clear — the wrong location entirely.
    struct Fixture {
        layout: ConditionalOutputLayout,
        storage: Arc<InMemoryStorageBackend>,
        per_round_root: String,
        summary_root: String,
    }

    fn fixture() -> Fixture {
        let storage = Arc::new(InMemoryStorageBackend::new());
        let layout =
            ConditionalOutputLayout::new("gs://bucket/out", Arc::clone(&storage) as Arc<_>);
        Fixture {
            layout,
            storage,
            per_round_root: "gs://bucket/out/per_round".to_string(),
            summary_root: "gs://bucket/out/summary".to_string(),
        }
    }

    impl Fixture {
        /// Seed a placeholder part file at
        /// `<root>/sample_set_id=<id>/<sub>/part-<idx>.parquet`, standing in for
        /// a prior run's output. Content is irrelevant; the guard scans by path.
        fn seed_part(&self, root: &str, sample_set: &str, sub: Option<&str>, part_idx: usize) {
            let mut dir = format!("{root}/sample_set_id={sample_set}");
            if let Some(sub) = sub {
                dir = format!("{dir}/{sub}");
            }
            self.storage
                .write_file(&format!("{dir}/part-{part_idx:08}.parquet"), b"x".to_vec())
                .expect("seed part file");
        }

        fn prepare(&self, mode: WriteMode) -> Result<(), Box<dyn Error>> {
            prepare_conditional_loci_output(
                mode,
                &self.layout,
                &self.per_round_root,
                &self.summary_root,
                SAMPLE_SET,
            )
        }

        fn keys(&self) -> Vec<String> {
            let mut keys: Vec<String> = self
                .storage
                .snapshot()
                .into_iter()
                .map(|(k, _)| k)
                .collect();
            keys.sort();
            keys
        }
    }

    #[test]
    fn error_if_exists_rejects_populated_per_round_root() {
        let f = fixture();
        // A prior run left a per-round part file (summary root is clean).
        f.seed_part(&f.per_round_root, SAMPLE_SET, Some("condition_num=0"), 0);

        let err = f
            .prepare(WriteMode::ErrorIfExists)
            .expect_err("error-if-exists must reject a populated per-round root");
        let msg = err.to_string();
        assert!(
            msg.contains("already exists") && msg.contains(SAMPLE_SET),
            "error must name the conflict and sample set, got: {msg}"
        );
        assert!(
            msg.contains("per-round"),
            "error must identify the conflicting dataset, got: {msg}"
        );
        assert!(
            msg.contains("gs://bucket/out/per_round/sample_set_id=cohortA"),
            "the conflict must name the real remote prefix, got: {msg}"
        );
    }

    #[test]
    fn error_if_exists_rejects_populated_summary_root() {
        let f = fixture();
        // A prior run left the single summary file (per-round root is clean).
        f.seed_part(&f.summary_root, SAMPLE_SET, None, 0);

        let err = f
            .prepare(WriteMode::ErrorIfExists)
            .expect_err("error-if-exists must reject a populated summary root");
        assert!(
            err.to_string().contains("summary"),
            "error must identify the summary dataset, got: {err}"
        );
    }

    #[test]
    fn error_if_exists_allows_a_clean_root() {
        fixture()
            .prepare(WriteMode::ErrorIfExists)
            .expect("error-if-exists must allow a clean output root");
    }

    #[test]
    fn error_if_exists_ignores_a_different_sample_set() {
        let f = fixture();
        // A part file for a *different* sample set must not block this run.
        f.seed_part(&f.per_round_root, "otherCohort", Some("condition_num=0"), 0);

        f.prepare(WriteMode::ErrorIfExists)
            .expect("a foreign sample-set partition must not trigger a conflict");
    }

    #[test]
    fn overwrite_clears_stale_part_files_before_write() {
        let f = fixture();
        // A prior run with MORE loci left several per-round part files plus the
        // summary. A re-run with fewer loci must not leave these stale files to
        // be mixed into a dataset scan. A foreign sample set must survive.
        f.seed_part(&f.per_round_root, SAMPLE_SET, Some("condition_num=0"), 7);
        f.seed_part(&f.per_round_root, SAMPLE_SET, Some("condition_num=1"), 7);
        f.seed_part(&f.summary_root, SAMPLE_SET, None, 0);
        f.seed_part(&f.per_round_root, "otherCohort", Some("condition_num=0"), 0);

        f.prepare(WriteMode::Overwrite)
            .expect("overwrite must succeed");

        assert_eq!(
            f.keys(),
            vec![
                "gs://bucket/out/per_round/sample_set_id=otherCohort/condition_num=0/\
                 part-00000000.parquet"
                    .to_string()
            ],
            "overwrite clears this run's sample_set partition under both roots \
             and nothing else"
        );
    }

    #[test]
    fn overwrite_on_a_clean_root_is_a_noop() {
        // Removing a non-existent prefix must not error.
        fixture()
            .prepare(WriteMode::Overwrite)
            .expect("overwrite on a clean root must be a no-op");
    }

    /// The preflight against a **real** object store.
    ///
    /// The in-memory tests above prove the scoped prefixes are built correctly,
    /// but they never issue a request. This exercises the two backend calls the
    /// guard actually depends on — `list_all_objects_with_prefix` to detect a
    /// populated prefix and `remove_dir_all` to clear one — where a wrong
    /// prefix means either a re-run silently mixes into a populated dataset or
    /// `overwrite` deletes the wrong objects. Skipped unless an endpoint is
    /// configured; see `crate::conditional::live_s3` for the MinIO recipe.
    #[test]
    fn preflight_detects_and_clears_a_real_object_store_prefix() {
        use crate::conditional::live_s3::{live_endpoint, skip_notice};

        let Some(live) = live_endpoint("preflight") else {
            return skip_notice("preflight_detects_and_clears_a_real_object_store_prefix");
        };
        let per_round_root = live.layout.loci_per_round_root(&live.root);
        let summary_root = live.layout.loci_summary_root(&live.root);
        let prepare = |mode| {
            prepare_conditional_loci_output(
                mode,
                &live.layout,
                &per_round_root,
                &summary_root,
                SAMPLE_SET,
            )
        };

        // A clean prefix passes.
        prepare(WriteMode::ErrorIfExists).expect("a clean remote root must be allowed");

        // Seed a prior run's part file plus one for a foreign sample set.
        let storage = live.layout.storage();
        let ours = format!(
            "{per_round_root}/sample_set_id={SAMPLE_SET}/condition_num=0/part-00000007.parquet"
        );
        let theirs = format!(
            "{per_round_root}/sample_set_id=otherCohort/condition_num=0/part-00000000.parquet"
        );
        for key in [&ours, &theirs] {
            storage
                .write_file(key, b"placeholder".to_vec())
                .expect("seed");
        }

        let err = prepare(WriteMode::ErrorIfExists)
            .expect_err("a populated remote prefix must be detected");
        assert!(err.to_string().contains("already exists"), "got: {err}");

        prepare(WriteMode::Overwrite).expect("overwrite must clear the remote prefix");
        assert_eq!(
            live.keys(),
            vec![
                "per_round/sample_set_id=otherCohort/condition_num=0/part-00000000.parquet"
                    .to_string()
            ],
            "overwrite clears only this run's sample_set partition"
        );
    }

    /// A local root must keep working unchanged; the same preflight serves
    /// both, so the local path needs its own guard.
    #[test]
    fn a_local_root_is_still_scanned_and_cleared() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let storage = empiroar_storage::create_storage_backend(&tmp.path().to_string_lossy())
            .expect("local backend");
        let layout = ConditionalOutputLayout::new(&tmp.path().to_string_lossy(), storage);
        let per_round_root = layout.loci_per_round_root(&tmp.path().to_string_lossy());
        let summary_root = layout.loci_summary_root(&tmp.path().to_string_lossy());

        let stale = std::path::Path::new(&per_round_root)
            .join(format!("sample_set_id={SAMPLE_SET}"))
            .join("condition_num=0")
            .join("part-00000007.parquet");
        std::fs::create_dir_all(stale.parent().expect("parent")).expect("mkdir");
        std::fs::write(&stale, b"x").expect("seed");

        let err = prepare_conditional_loci_output(
            WriteMode::ErrorIfExists,
            &layout,
            &per_round_root,
            &summary_root,
            SAMPLE_SET,
        )
        .expect_err("error-if-exists must see the local part file");
        assert!(err.to_string().contains("already exists"), "got: {err}");

        prepare_conditional_loci_output(
            WriteMode::Overwrite,
            &layout,
            &per_round_root,
            &summary_root,
            SAMPLE_SET,
        )
        .expect("overwrite must clear the local partition");
        assert!(!stale.exists(), "overwrite must remove the local part file");
    }
}

/// A remote `--output` must not be refused up front on the loci entry
/// point either. `run_gwas_conditional_loci` is re-exported `pub` from the crate
/// root, so it is reachable without the CLI and needs its own pin.
///
/// Like the region-mode pin, the test runs in a fresh process with no storage
/// policy accepted: a remote root gets past any scheme guard and reaches
/// remote storage setup for the output layout the run session starts on,
/// where the storage owner refuses before any client is built or request is
/// sent, whatever ran before it.
#[cfg(test)]
mod remote_output_acceptance_tests {
    use super::ConditionalLociConfig;
    use crate::conditional_loci::discovery::LocusStrategy;
    use crate::test_support::{minimal_gwas_config, rerun_in_fresh_process};

    /// The phrase the deleted guard's message was built around.
    const GUARD_PHRASE: &str = "does not support a remote --output";
    /// The storage owner's refusal while no policy is accepted.
    const POLICY_REFUSAL: &str = "storage policy not accepted";

    fn config_with_output(output_dir: &str) -> ConditionalLociConfig {
        ConditionalLociConfig {
            base: minimal_gwas_config(output_dir),
            gwas_output: String::new(),
            sample_set_id: "cohortA".to_string(),
            phenotype_id: "pheno".to_string(),
            target_chromosomes: Vec::new(),
            strategy: LocusStrategy::FixedMerge,
            buffer_bp: 250_000,
            extend_gap_bp: 0,
            max_locus_span_bp: 0,
            locus_p_threshold: 5e-8,
            p_stop_threshold: 5e-8,
            max_rounds: 2,
            label_ld: false,
            region_label: None,
            output_dir: output_dir.to_string(),
        }
    }

    fn error_for(output_dir: &str) -> String {
        super::run_gwas_conditional_loci(config_with_output(output_dir))
            .expect_err("an inert config must not complete a run")
            .to_string()
    }

    #[test]
    fn remote_outputs_reach_remote_storage_setup() {
        if !rerun_in_fresh_process(module_path!(), "remote_outputs_reach_remote_storage_setup") {
            return;
        }
        // Empty buckets: a leaked policy fails in store construction with
        // "Missing bucket" and no client. A named bucket would build one.
        for output in ["s3:///conditional-loci", "gs:///conditional-loci"] {
            let msg = error_for(output);
            assert!(
                msg.contains(POLICY_REFUSAL)
                    && !msg.contains(GUARD_PHRASE)
                    && !msg.contains("Missing bucket")
                    && !msg.contains("Failed to create"),
                "'{output}' must be the unconfigured-owner refusal, before store \
                 construction, got: {msg}"
            );
            assert!(
                matches!(
                    empiroar_storage::storage_runtime_state(),
                    empiroar_storage::StorageRuntimeState::Unconfigured
                ),
                "'{output}' must leave the storage owner unconfigured"
            );
        }
        let local = "/tmp/empiroar-conditional-loci-output-test";
        let msg = error_for(local);
        assert!(
            !msg.contains(GUARD_PHRASE),
            "'{local}' must reach the analysis, got: {msg}"
        );
    }
}

/// Sidecar lifecycle of `run_gwas_conditional_loci`. The staged prior GWAS
/// has no significant rows, so a run with it succeeds after discovery without
/// conditioning any locus.
#[cfg(test)]
mod lifecycle_tests {
    use super::{run_gwas_conditional_loci, ConditionalLociConfig};
    use crate::conditional_loci::discovery::LocusStrategy;
    use crate::conditional_loci::metadata::CONDITIONAL_LOCI_RUN;
    use crate::test_support::minimal_gwas_config;
    use arrow::array::{Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use empiroar_runtime::run_metadata::{read_run_metadata, RunId};
    use empiroar_storage::{LocalStorageBackend, WriteMode};
    use parquet::arrow::arrow_writer::ArrowWriter;
    use std::path::PathBuf;
    use std::sync::Arc;

    const RUN_ID: &str = "loci-cohort-1";

    struct Fixture {
        dir: tempfile::TempDir,
    }

    impl Fixture {
        fn new() -> Self {
            let fixture = Self {
                dir: tempfile::tempdir().expect("tempdir"),
            };
            fixture.stage_nonsignificant_gwas();
            fixture.stage_genotype_metadata();
            fixture
        }

        fn path(&self, name: &str) -> String {
            self.dir
                .path()
                .join(name)
                .to_str()
                .expect("utf8")
                .to_string()
        }

        fn stage_nonsignificant_gwas(&self) {
            let part = self
                .dir
                .path()
                .join("prior-gwas/sample_set_id=cohortA/phenotype_id=bmi/chrom=chr1");
            std::fs::create_dir_all(&part).expect("gwas partition");
            let schema = Arc::new(Schema::new(vec![
                Field::new("genetic_entity_id", DataType::Utf8, false),
                Field::new("position", DataType::UInt32, false),
                Field::new("p_value", DataType::Float64, false),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(vec!["chr1:100:A:G"])),
                    Arc::new(UInt32Array::from(vec![100u32])),
                    Arc::new(Float64Array::from(vec![0.5f64])),
                ],
            )
            .expect("discovery batch");
            let file = std::fs::File::create(part.join("part.parquet")).expect("create gwas part");
            let mut writer = ArrowWriter::try_new(file, schema, None).expect("arrow writer");
            writer.write(&batch).expect("write gwas part");
            writer.close().expect("close gwas part");
        }

        fn stage_genotype_metadata(&self) {
            let dataset = self.dir.path().join("genotypes");
            std::fs::create_dir_all(&dataset).expect("genotype dir");
            std::fs::write(
                dataset.join("metadata.json"),
                r#"{
  "total_sample_count": 1,
  "total_entity_count": 0,
  "sample_ids": ["s1"],
  "description": "empty cohort",
  "file_mappings": [],
  "package_version": "0.1.0",
  "last_updated_utc": "2024-01-01T00:00:00Z"
}"#,
            )
            .expect("genotype metadata");
        }

        fn config(&self, write_mode: WriteMode, description: &str) -> ConditionalLociConfig {
            let output = self.path("out");
            let mut base = minimal_gwas_config(&output);
            base.write_mode = write_mode;
            base.annotations.run_id = Some(RunId::parse(RUN_ID).expect("safe run id"));
            base.annotations.description = Some(description.to_string());
            base.genetic_data_path = self.path("genotypes");
            ConditionalLociConfig {
                base,
                gwas_output: self.path("prior-gwas"),
                sample_set_id: "cohortA".to_string(),
                phenotype_id: "bmi".to_string(),
                target_chromosomes: vec!["1".to_string()],
                strategy: LocusStrategy::FixedMerge,
                buffer_bp: 250_000,
                extend_gap_bp: 0,
                max_locus_span_bp: 0,
                locus_p_threshold: 5e-8,
                p_stop_threshold: 5e-8,
                max_rounds: 2,
                label_ld: false,
                region_label: Some("screen".to_string()),
                output_dir: output,
            }
        }

        fn failing_config(&self, description: &str) -> ConditionalLociConfig {
            let mut config = self.config(WriteMode::ErrorIfExists, description);
            config.gwas_output = self.path("missing-gwas");
            config
        }

        fn run_root(&self) -> PathBuf {
            self.dir
                .path()
                .join(format!("out/conditional_loci/screen_bmi_cohortA_{RUN_ID}"))
        }

        fn sidecar_path(&self) -> PathBuf {
            self.run_root()
                .join("metadata")
                .join(CONDITIONAL_LOCI_RUN.file_name(RUN_ID))
        }

        fn sidecar(&self) -> serde_json::Value {
            read_run_metadata(
                &LocalStorageBackend::new(),
                self.run_root().to_str().expect("utf8"),
                CONDITIONAL_LOCI_RUN,
                RUN_ID,
            )
            .expect("sidecar")
        }

        /// A summary part file standing in for results a prior run left.
        fn plant_summary_part(&self) -> PathBuf {
            let partition = self.run_root().join("summary/sample_set_id=cohortA");
            std::fs::create_dir_all(&partition).expect("summary partition");
            let part = partition.join("part-00000000.parquet");
            std::fs::write(&part, b"prior results").expect("summary part");
            part
        }
    }

    #[test]
    fn annotation_run_id_names_outcome_and_sidecar_suffix() {
        let fixture = Fixture::new();
        let outcome = run_gwas_conditional_loci(fixture.config(WriteMode::ErrorIfExists, "screen"))
            .expect("empty discovery returns an outcome");

        assert_eq!(outcome.run_id, RUN_ID);
        assert!(outcome.loci.is_empty(), "no significant rows means no loci");
        let sidecar = outcome.metadata_path.expect("sidecar path");
        assert!(
            sidecar.ends_with(
                "/conditional_loci/screen_bmi_cohortA_loci-cohort-1/metadata/conditional_loci_run__loci-cohort-1.jsonl"
            ),
            "sidecar suffix must carry the annotation id, got {sidecar}"
        );
        let doc = fixture.sidecar();
        assert_eq!(doc["status"], "ok");
        assert_eq!(doc["analysis_type"], "gwas_conditional_loci");
        assert_eq!(doc["analysis_specific"]["total_rounds"], 0);
    }

    #[test]
    fn error_if_exists_rerun_fails_before_result_files_change() {
        let fixture = Fixture::new();
        run_gwas_conditional_loci(fixture.config(WriteMode::ErrorIfExists, "first")).unwrap();
        let part = fixture.plant_summary_part();
        let sidecar = std::fs::read(fixture.sidecar_path()).unwrap();

        let err = run_gwas_conditional_loci(fixture.config(WriteMode::ErrorIfExists, "second"))
            .expect_err("a finished run id must be refused under error-if-exists");

        assert!(
            err.to_string().contains("run metadata already exists"),
            "{err}"
        );
        assert_eq!(std::fs::read(&part).unwrap(), b"prior results");
        assert_eq!(std::fs::read(fixture.sidecar_path()).unwrap(), sidecar);
    }

    #[test]
    fn overwrite_rerun_replaces_result_files_and_sidecar() {
        let fixture = Fixture::new();
        run_gwas_conditional_loci(fixture.config(WriteMode::ErrorIfExists, "first")).unwrap();
        let part = fixture.plant_summary_part();

        run_gwas_conditional_loci(fixture.config(WriteMode::Overwrite, "second")).unwrap();

        assert!(
            !part.exists(),
            "overwrite clears the prior summary partition"
        );
        let doc = fixture.sidecar();
        assert_eq!(doc["status"], "ok");
        assert_eq!(doc["description"], "second");
    }

    #[test]
    fn discovery_error_after_id_assignment_writes_failed_sidecar() {
        let fixture = Fixture::new();
        let mut config = fixture.failing_config("missing gwas");
        config.base.annotations.tags = vec!["cohort".to_string()];

        let err = run_gwas_conditional_loci(config)
            .expect_err("missing prior GWAS output must fail after the id is assigned");

        assert!(
            err.to_string().contains("GWAS") || err.to_string().contains("Parquet"),
            "the original discovery error must still be returned, got: {err}"
        );
        let doc = fixture.sidecar();
        assert_eq!(doc["status"], "failed");
        assert_eq!(doc["run_id"], RUN_ID);
        assert_eq!(doc["analysis_type"], "gwas_conditional_loci");
        assert_eq!(doc["description"], "missing gwas");
        assert_eq!(doc["tags"], serde_json::json!(["cohort"]));
        let parameters = &doc["analysis_specific"]["parameters"];
        assert_eq!(parameters["sample_set_id"], "cohortA");
        assert_eq!(parameters["phenotype_id"], "bmi");
        assert_eq!(parameters["gwas_output"], fixture.path("missing-gwas"));
        assert_eq!(parameters["target_chromosomes"], serde_json::json!(["1"]));
        assert_eq!(parameters["locus_p_threshold"], 5e-8);
        assert_eq!(parameters["p_stop_threshold"], 5e-8);
        assert_eq!(parameters["max_rounds"], 2);
        assert!(
            doc["analysis_specific"]["loci"]
                .as_array()
                .expect("loci catalog")
                .is_empty(),
            "a failed run must not invent locus results"
        );
    }

    #[test]
    fn retry_after_a_failed_run_replaces_the_failed_sidecar_under_error_if_exists() {
        let fixture = Fixture::new();
        run_gwas_conditional_loci(fixture.failing_config("failed")).unwrap_err();
        let failed_created_at = fixture.sidecar()["created_at"].clone();
        std::thread::sleep(std::time::Duration::from_millis(1_100));

        run_gwas_conditional_loci(fixture.config(WriteMode::ErrorIfExists, "retry")).unwrap();

        let doc = fixture.sidecar();
        assert_eq!(doc["status"], "ok");
        assert_eq!(doc["description"], "retry");
        assert_ne!(
            doc["created_at"], failed_created_at,
            "created_at must be the retry's start, not the failed document's"
        );
    }

    #[test]
    fn unreadable_existing_sidecar_is_refused_as_live_before_discovery() {
        let fixture = Fixture::new();
        std::fs::create_dir_all(fixture.sidecar_path().parent().unwrap()).unwrap();
        std::fs::write(fixture.sidecar_path(), b"not json").unwrap();

        let err = run_gwas_conditional_loci(fixture.failing_config("blocked"))
            .expect_err("an unclassifiable sidecar is not a failed run");

        assert!(
            err.to_string().contains("run metadata already exists"),
            "{err}"
        );
        assert_eq!(std::fs::read(fixture.sidecar_path()).unwrap(), b"not json");
    }
}

#[cfg(test)]
mod stepwise_base_tests {
    use super::ConditionalLociConfig;
    use crate::binary_correction::BinaryCorrection;
    use crate::conditional_loci::discovery::LocusStrategy;
    use crate::test_support::minimal_gwas_config;

    fn config(dir: &std::path::Path) -> ConditionalLociConfig {
        let output = dir.to_str().unwrap().to_string();
        ConditionalLociConfig {
            base: minimal_gwas_config(&output),
            gwas_output: "/does/not/exist".to_string(),
            sample_set_id: "eur".to_string(),
            phenotype_id: "bmi".to_string(),
            target_chromosomes: Vec::new(),
            strategy: LocusStrategy::FixedMerge,
            buffer_bp: 500_000,
            extend_gap_bp: 500_000,
            max_locus_span_bp: 10_000_000,
            locus_p_threshold: 5e-8,
            p_stop_threshold: 5e-8,
            max_rounds: 2,
            label_ld: false,
            region_label: None,
            output_dir: output,
        }
    }

    fn refusal(config: ConditionalLociConfig, dir: &std::path::Path) -> String {
        let err = super::run_gwas_conditional_loci(config).expect_err("refused");
        assert!(std::fs::read_dir(dir).unwrap().next().is_none());
        err.to_string()
    }

    #[test]
    fn an_invalid_correction_is_refused_before_discovery() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = config(dir.path());
        config.base.binary_correction = BinaryCorrection::Spa;
        config.base.spa_pthresh = 0.05;
        let message = refusal(config, dir.path());
        assert!(
            message.contains("--binary-correction spa requires"),
            "{message}"
        );
    }

    #[test]
    fn a_base_with_conditioning_covariates_is_refused_before_discovery() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = config(dir.path());
        config.base.conditioning_covariates = vec![crate::conditional::ConditioningCovariate {
            variant_id: "chr1:150:A:G".to_string(),
            dosage: Vec::new(),
        }];
        let message = refusal(config, dir.path());
        assert!(message.contains("would drop them"), "{message}");
    }

    #[test]
    fn append_skip_existing_is_refused_before_the_sidecar_or_discovery() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = config(dir.path());
        config.base.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
        assert_eq!(
            refusal(config, dir.path()),
            "gwas-conditional-loci: --write-mode append-skip-existing is not supported for a \
             conditional-loci run; supported: error-if-exists, overwrite"
        );
    }
}
