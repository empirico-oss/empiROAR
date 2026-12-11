//! Stepwise conditional analysis orchestrator.

use std::error::Error;
use std::time::Instant;

use log::{info, warn};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_identity::variant_utils::RegionalInterval;
use empiroar_runtime::run_metadata::{RunId, RunReport, RunSession};
use empiroar_storage::{UnsupportedWriteMode, WriteMode, WriteModeSupport};

use crate::conditional::covariate::ConditioningCovariate;
use crate::conditional::dosage::conditioning_covariate_for_variant;
use crate::conditional::layout::{ConditionalOutputLayout, RegionNaming};
use crate::conditional::lead_select::{select_lead, z_score};
use crate::conditional::per_round_parquet::{PerRoundParquetWriter, PerRoundRow};
use crate::conditional::run_metadata::{gwas_conditional_payload, GWAS_CONDITIONAL_RUN};
use crate::conditional::spool_writer::write_text;
use crate::conditional::summary::{ConditionalSummary, ConditionalSummaryRow};
use crate::entities::AssociationResult;
use crate::run::GwasConfig;

/// How a conditional-analysis region is specified.
#[derive(Debug, Clone)]
pub enum ConditionalRegionSpec {
    /// An explicit `chr:start-end` interval.
    Interval(RegionalInterval),
    /// A seed/anchor variant plus a flanking window (in base pairs) on each
    /// side. The interval is derived from the anchor's position.
    AnchorWindow {
        anchor_variant: String,
        flank_bp: u32,
    },
}

impl ConditionalRegionSpec {
    /// Resolve to the interval the round loop writes onto the per-round
    /// `GwasConfig`, plus the optional anchor variant id.
    pub fn resolve(&self) -> Result<(RegionalInterval, Option<String>), Box<dyn Error>> {
        match self {
            ConditionalRegionSpec::Interval(interval) => Ok((interval.clone(), None)),
            ConditionalRegionSpec::AnchorWindow {
                anchor_variant,
                flank_bp,
            } => {
                let parsed = empiroar_core::variant_id::parse(anchor_variant).ok_or_else(
                    || -> Box<dyn Error> {
                        format!("anchor variant '{anchor_variant}' is not a chr:pos:ref:alt id")
                            .into()
                    },
                )?;
                let chromosome = empiroar_core::chromosome::canonical(&parsed.chrom)
                    .map(|c| c.into_owned())
                    .unwrap_or(parsed.chrom.clone());
                let start_pos = parsed.position.saturating_sub(*flank_bp).max(1);
                let end_pos = parsed.position.saturating_add(*flank_bp);
                Ok((
                    RegionalInterval {
                        chromosome,
                        start_pos,
                        end_pos,
                    },
                    Some(anchor_variant.clone()),
                ))
            }
        }
    }
}

/// Configuration for a stepwise conditional analysis run.
#[derive(Debug, Clone)]
pub struct ConditionalGwasConfig {
    /// Base GWAS configuration. `regional_analyses`, `conditioning_covariates`,
    /// and `return_results_in_memory` are managed by the orchestrator per
    /// round and should be left at their defaults here.
    pub base: GwasConfig,
    /// Regions to analyze; one independent conditional analysis per region.
    pub regions: Vec<ConditionalRegionSpec>,
    /// Stop conditioning once the round's lead p-value exceeds this threshold.
    pub p_stop_threshold: f64,
    /// Maximum number of conditioning rounds per region (round 0 included).
    pub max_rounds: usize,
    /// Emit the full per-round region GWAS statistics (labeled by round and
    /// index variant) as TSV alongside the summary.
    pub emit_per_round: bool,
    /// Emit the full per-round region GWAS statistics as a single flat Parquet
    /// file keyed by a `condition_num` column (one row group per round, not a
    /// directory partition). This is the columnar analogue of `emit_per_round`;
    /// the two are independent and may both be enabled.
    pub emit_per_round_parquet: bool,
    /// Label every region variant with its LD `R2` to the round's lead.
    pub label_ld: bool,
    /// Output directory root for summary and per-round files.
    pub output_dir: String,
    /// Optional gene/region label used in output file names.
    pub region_label: Option<String>,
    /// User-supplied variants of interest (`chr:pos:ref:alt`). These are tracked
    /// and reported in the summary alongside the selected leads (so their
    /// per-round p-value decay and LD to each round's lead can be inspected) but
    /// are never auto-conditioned unless independently selected as a lead.
    pub variants_of_interest: Vec<String>,
}

/// Result of a conditional run: one summary per region.
#[derive(Debug, Default)]
pub struct ConditionalRunOutcome {
    pub summaries: Vec<(String, ConditionalSummary)>,
}

/// Boundary provenance the CLI or Python caller captured.
///
/// A constructed config uses [`ConditionalProvenance::from_config`]: empty
/// set, source `Cli`, `threads_explicit = false`.
#[derive(Debug, Clone)]
pub struct ConditionalProvenance {
    pub explicit: std::collections::BTreeSet<String>,
    pub source: empiroar_runtime::parameter_report::ParameterSource,
    pub threads_explicit: bool,
    pub output_schema_allow_partial: bool,
    /// Raw `--variant-list` string. Absent on a
    /// constructed config, including an in-memory round.
    pub variant_list_source: Option<String>,
}

impl ConditionalProvenance {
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

impl Default for ConditionalProvenance {
    fn default() -> Self {
        Self::from_config()
    }
}

/// Admit `mode` for a `gwas-conditional` run. Every region file is named by
/// the run, so there is no unit to skip. Does no I/O, so the CLI admits with
/// it before resolving any input file, and the runner admits again for
/// library callers.
pub fn admit_gwas_conditional_write_mode(
    mode: WriteMode,
) -> Result<WriteMode, UnsupportedWriteMode> {
    Ok(WriteModeSupport {
        overwrite: true,
        append_skip_existing: false,
    }
    .admit((), mode, "gwas-conditional", "a conditional region run")?
    .mode())
}

/// Run stepwise conditional analysis across all configured regions.
///
/// The run id comes from `config.base.annotations` (generated when absent) and
/// names both the region files and the sidecar. `append-skip-existing` is
/// refused ([`admit_gwas_conditional_write_mode`]) before the session opens or
/// the genotype and phenotype data are read. The sidecar follows the admitted
/// mode, so an error-if-exists rerun of a finished id fails before any region
/// file is written.
pub fn run_gwas_conditional(
    config: ConditionalGwasConfig,
) -> Result<ConditionalRunOutcome, Box<dyn Error>> {
    run_gwas_conditional_with_provenance(config, ConditionalProvenance::from_config())
}

/// [`run_gwas_conditional`] with the boundary occurrence set.
///
/// One report is logged, after the session id is known and before work.
/// Inner in-memory GWAS rounds do not log.
pub fn run_gwas_conditional_with_provenance(
    config: ConditionalGwasConfig,
    provenance: ConditionalProvenance,
) -> Result<ConditionalRunOutcome, Box<dyn Error>> {
    if config.regions.is_empty() {
        return Err("no regions configured for conditional analysis".into());
    }
    if config.max_rounds == 0 {
        return Err("max_rounds must be at least 1".into());
    }
    config.base.validate_stepwise_base("gwas-conditional")?;
    config
        .base
        .output_schema
        .require_all("gwas-conditional")
        .map_err(|error| -> Box<dyn Error> { error.to_string().into() })?;
    let write_mode = admit_gwas_conditional_write_mode(config.base.write_mode)?;

    let report = crate::conditional::parameter_report::parameter_report_for(
        &config,
        &provenance.explicit,
        provenance.source,
        provenance.threads_explicit,
        provenance.output_schema_allow_partial,
        provenance.variant_list_source.as_deref(),
    )?;
    let opened = RunSession::open(
        GWAS_CONDITIONAL_RUN,
        config.base.annotations.clone(),
        config.output_dir.trim_end_matches('/'),
        write_mode,
    );
    let session = match opened {
        Ok(session) => session,
        Err(error) => {
            report.log(
                "gwas-conditional",
                config
                    .base
                    .annotations
                    .run_id
                    .as_ref()
                    .map(|id| id.as_str()),
            );
            return Err(error.into());
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("gwas-conditional", Some(session.run_id().as_str()));
    session.run(
        |session| {
            let outcome = run_gwas_conditional_analysis(&config, session.run_id().as_str())?;
            let payload = gwas_conditional_payload(&config, Some(&outcome));
            Ok((outcome, RunReport::ok(payload)))
        },
        || gwas_conditional_payload(&config, None),
    )
}

fn run_gwas_conditional_analysis(
    config: &ConditionalGwasConfig,
    run_id: &str,
) -> Result<ConditionalRunOutcome, Box<dyn Error>> {
    // Every artifact this run writes is resolved and transported through
    // this layout, so a local directory, `s3://`, and `gs://` are all
    // served by the same code path. A remote root consumes the accepted
    // storage policy; a local root never consults the owner.
    let storage = empiroar_storage::create_storage_backend(&config.output_dir)
        .map_err(|e| -> Box<dyn Error> { e.to_string().into() })?;
    let layout = ConditionalOutputLayout::new(&config.output_dir, storage);

    // The genotype repository is opened once for the whole run: dataset
    // sample order (conditioning dosages), region genotypes for LD
    // labeling, and every round's GWAS. On a remote dataset an open is a
    // whole-object GET of `metadata.json` plus a re-parse of the sample-id
    // list. The LOCO cache starts empty and is filled by the first round
    // that needs it.
    let repo = crate::run::open_genotype_repository(
        &config.base.genetic_data_path,
        config.base.block_size,
    )?;
    let dataset_sample_ids = repo.metadata.sample_ids.clone();
    let handles = crate::run::SharedRunHandles {
        genotype_repository: Some(repo),
        ..Default::default()
    };
    let phenotype_name = phenotype_label(&config.base);
    run_gwas_conditional_body(
        config,
        &layout,
        &handles,
        &dataset_sample_ids,
        &phenotype_name,
        run_id,
    )
}

fn run_gwas_conditional_body(
    config: &ConditionalGwasConfig,
    layout: &ConditionalOutputLayout,
    handles: &crate::run::SharedRunHandles,
    dataset_sample_ids: &[String],
    phenotype_name: &str,
    run_id: &str,
) -> Result<ConditionalRunOutcome, Box<dyn Error>> {
    let mut outcome = ConditionalRunOutcome::default();

    for spec in &config.regions {
        empiroar_core::cancel::check_cancelled()?;
        let (interval, anchor_variant) = spec.resolve()?;
        info!(
            "Conditional analysis region {}:{}-{} (anchor={:?})",
            interval.chromosome, interval.start_pos, interval.end_pos, anchor_variant
        );

        let region_summary = run_region(
            config,
            layout,
            handles,
            dataset_sample_ids,
            &interval,
            anchor_variant.as_deref(),
            phenotype_name,
            run_id,
        )?;

        let region_key = region_key(&interval, config.region_label.as_deref());
        outcome.summaries.push((region_key, region_summary));
    }

    Ok(outcome)
}

/// Knobs for the region round loop, decoupled from the file-emitting
/// [`ConditionalGwasConfig`] so the reusable core ([`run_region_core`]) can be
/// driven by both the anchor/region `gwas-conditional` command and the
/// genome-wide `gwas-conditional-loci` orchestrator.
#[derive(Debug, Clone)]
pub struct RegionRoundParams {
    /// Stop conditioning once the round's lead p-value exceeds this threshold.
    pub p_stop_threshold: f64,
    /// Maximum number of conditioning rounds (round 0 included).
    pub max_rounds: usize,
    /// Compute each region variant's LD `R2` to the round's lead.
    pub label_ld: bool,
    /// Optional prefix for per-round progress logs (e.g. a locus id or
    /// `"locus 3/28 <id>"`), so the genome-wide orchestrator's interleaved
    /// round logs stay attributable to their locus. `None` (the single-region
    /// command) logs without a prefix.
    pub log_context: Option<String>,
}

impl RegionRoundParams {
    /// Convenience constructor with no log context (single-region command).
    pub fn new(p_stop_threshold: f64, max_rounds: usize, label_ld: bool) -> Self {
        Self {
            p_stop_threshold,
            max_rounds,
            label_ld,
            log_context: None,
        }
    }
}

/// Why the stepwise-conditional round loop stopped for a region.
///
/// The variant carries the interpretation of [`RegionRoundData::residual_min_p_value`]:
/// for [`StopReason::PStopThreshold`] the residual is the best remaining
/// eligible p-value that failed to clear the stop threshold; for the exhaustion
/// variants it is `None` because no further eligible signal was probed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// A round produced an eligible lead whose p-value exceeded
    /// `p_stop_threshold`; the residual p-value is that failing lead's p-value
    /// (the lowest remaining eligible signal that did not clear the threshold).
    ///
    /// That round is still emitted (`condition_num == rounds_run`) but its peak
    /// is not conditioned on. See the crate-level conditioned-vs-emitted contract
    /// on [`crate::conditional`].
    PStopThreshold,
    /// The loop executed all `max_rounds` rounds, each of which conditioned on a
    /// lead below the stop threshold. Signal below threshold may remain but was
    /// not probed (no residual p-value is recorded).
    MaxRounds,
    /// A round returned no association results for the region; conditioning
    /// could not continue.
    NoResults,
    /// A round returned results but none were eligible to be a lead (all were
    /// Fisher-exact, errored, non-finite, or already selected); no
    /// covariate-adjusted signal remains to condition on.
    NoEligibleLead,
}

impl StopReason {
    /// Stable snake_case label for metadata serialization.
    pub fn label(self) -> &'static str {
        match self {
            StopReason::PStopThreshold => "p_stop_threshold",
            StopReason::MaxRounds => "max_rounds",
            StopReason::NoResults => "no_results",
            StopReason::NoEligibleLead => "no_eligible_lead",
        }
    }
}

/// Output of the region round loop, independent of any persistence choice.
///
/// The full per-round per-variant statistics are streamed to the caller's
/// [`PerRoundSink`] during the round loop and are not retained here; only the
/// trimmed lead/VOI [`summary`](Self::summary) (bounded by tracked variants x
/// rounds) plus small run metadata are returned. The caller decides how to
/// persist each round's rows (standalone per-region files for `gwas-conditional`,
/// or shared hive-partitioned writers for `gwas-conditional-loci`).
#[derive(Debug)]
pub struct RegionRoundData {
    /// Trimmed summary: one row per (tracked variant x round).
    pub summary: ConditionalSummary,
    /// Independent signals: leads that cleared `p_stop_threshold` and were
    /// conditioned on, in selection order. Matches the `is_lead` rows.
    pub selected_leads: Vec<String>,
    /// Conditioned round count. On [`StopReason::PStopThreshold`] the files
    /// also contain `condition_num == rounds_run` (unconditioned residual).
    pub rounds_run: usize,
    /// Why the round loop stopped. See [`StopReason`] for how this qualifies
    /// [`residual_min_p_value`](Self::residual_min_p_value).
    pub stop_reason: StopReason,
    /// Lowest eligible p-value remaining in the final (stopping) round. `Some`
    /// only for [`StopReason::PStopThreshold`], where it is the best remaining
    /// eligible signal that failed to clear the stop threshold; `None` for the
    /// exhaustion variants, where no further eligible signal was probed.
    pub residual_min_p_value: Option<f64>,
}

impl Default for RegionRoundData {
    fn default() -> Self {
        Self {
            summary: ConditionalSummary::default(),
            selected_leads: Vec::new(),
            rounds_run: 0,
            stop_reason: StopReason::MaxRounds,
            residual_min_p_value: None,
        }
    }
}

/// Sink for a region's per-round statistics, invoked once per executed round
/// with that round's rows.
///
/// [`run_region_core`] hands each round's full per-variant statistics to the
/// sink the moment the round completes, then drops them, so peak memory stays
/// bounded to a single round regardless of region size or round count. The
/// caller decides what to do with each round's rows (write a parquet part file,
/// append a TSV, collect for a test), and nothing accumulates across rounds in
/// the core.
pub trait PerRoundSink {
    /// Consume one executed round's rows. `round` is the zero-based round index
    /// (0 = unconditioned). Implementations must not retain `rows` past the
    /// call if they intend to keep memory bounded.
    fn on_round(&mut self, round: usize, rows: &[PerRoundRow]) -> Result<(), Box<dyn Error>>;
}

/// No-op sink for callers that do not persist per-round rows.
pub struct NullPerRoundSink;

impl PerRoundSink for NullPerRoundSink {
    fn on_round(&mut self, _round: usize, _rows: &[PerRoundRow]) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}

/// Fan one round's rows out to two sinks in order (e.g. per-round parquet and
/// per-round TSV for the single-region command when both are enabled).
pub struct TeePerRoundSink<'a> {
    pub first: &'a mut dyn PerRoundSink,
    pub second: &'a mut dyn PerRoundSink,
}

impl PerRoundSink for TeePerRoundSink<'_> {
    fn on_round(&mut self, round: usize, rows: &[PerRoundRow]) -> Result<(), Box<dyn Error>> {
        self.first.on_round(round, rows)?;
        self.second.on_round(round, rows)?;
        Ok(())
    }
}

/// Execute the round loop for a single region and persist standalone per-region
/// output files (summary TSV, optional per-round TSV/Parquet). Used by the
/// anchor/region `gwas-conditional` command.
#[allow(clippy::too_many_arguments)]
fn run_region(
    config: &ConditionalGwasConfig,
    layout: &ConditionalOutputLayout,
    handles: &crate::run::SharedRunHandles,
    dataset_sample_ids: &[String],
    interval: &RegionalInterval,
    anchor_variant: Option<&str>,
    phenotype_name: &str,
    run_id: &str,
) -> Result<ConditionalSummary, Box<dyn Error>> {
    let round_params =
        RegionRoundParams::new(config.p_stop_threshold, config.max_rounds, config.label_ld);

    let naming = region_naming(config, interval, phenotype_name, run_id);

    // Build the per-round sinks up front so the core can stream each round's
    // rows straight to the destination (no in-memory buffering across rounds).
    // Both the optional per-round TSV and the optional per-round parquet are
    // debugging conveniences specific to this command; when both are on, tee to
    // both.
    let parquet_uri = layout.per_round_parquet(&naming);
    let mut parquet_sink = config
        .emit_per_round_parquet
        .then(|| PerRoundParquetSink::new(&parquet_uri, layout.storage()));
    let mut tsv_sink = config
        .emit_per_round
        .then(|| PerRoundTsvSink::new(layout.clone(), naming.clone()));

    // The single-region command carries no shared-dataset identity: empty
    // `sample_set_id`/`locus_id` preserve the original flat per-round layout.
    // Dispatch to the core with whichever sink(s) are enabled; teeing when both
    // per-round outputs are requested.
    let run_core = |sink: &mut dyn PerRoundSink| -> Result<RegionRoundData, Box<dyn Error>> {
        run_region_core(
            &config.base,
            handles,
            dataset_sample_ids,
            interval,
            anchor_variant,
            phenotype_name,
            &config.variants_of_interest,
            &round_params,
            run_id,
            "",
            "",
            sink,
        )
    };
    let data = match (parquet_sink.as_mut(), tsv_sink.as_mut()) {
        (Some(p), Some(t)) => run_core(&mut TeePerRoundSink {
            first: p,
            second: t,
        })?,
        (Some(p), None) => run_core(p)?,
        (None, Some(t)) => run_core(t)?,
        (None, None) => run_core(&mut NullPerRoundSink)?,
    };

    if let Some(parquet_sink) = parquet_sink {
        let wrote = parquet_sink.finish()?;
        if wrote {
            info!("Wrote per-round conditional parquet file to {parquet_uri}");
        }
    }

    // Persist the region summary TSV.
    let summary_uri = layout.summary_tsv(&naming);
    data.summary.write_tsv(&summary_uri, layout.storage())?;
    info!("Wrote conditional summary to {summary_uri}");

    Ok(data.summary)
}

/// Reusable region round loop: run GWAS in `interval`, pick the lead, condition
/// on it, repeat. Each executed round's full per-variant statistics are streamed
/// to `sink` the moment the round completes (and then dropped), so peak memory
/// stays bounded to a single round regardless of region size or round count.
/// Returns the trimmed summary plus run metadata, without writing any files.
/// Shared by the anchor/region `gwas-conditional` command and the
/// `gwas-conditional-loci` orchestrator.
///
/// `sample_set_id` and `locus_id` are stamped onto every emitted [`PerRoundRow`]
/// (and, by the caller, onto summary rows) so the loci orchestrator can
/// concatenate many regions into one shared dataset; pass empty strings for the
/// single-region command.
#[allow(clippy::too_many_arguments)]
pub fn run_region_core(
    base: &GwasConfig,
    handles: &crate::run::SharedRunHandles,
    dataset_sample_ids: &[String],
    interval: &RegionalInterval,
    anchor_variant: Option<&str>,
    phenotype_name: &str,
    variants_of_interest: &[String],
    round_params: &RegionRoundParams,
    run_id: &str,
    sample_set_id: &str,
    locus_id: &str,
    sink: &mut dyn PerRoundSink,
) -> Result<RegionRoundData, Box<dyn Error>> {
    // The round loop hands the whole handle set to each round's GWAS, but the LD
    // labeling and conditioning-dosage reads below need the genotype repository
    // directly, so both callers are required to have opened it.
    let repo = handles
        .genotype_repository
        .as_ref()
        .ok_or("conditional analysis requires an already-open genotype repository")?;

    let mut conditioning: Vec<ConditioningCovariate> = Vec::new();
    let mut selected_ids: Vec<String> = Vec::new();

    // Per-round captures retained so the trimmed summary can be assembled after
    // the round loop: each executed round contributes its full result set, the
    // selected lead id, and (when LD labeling is on) the R2 of every variant to
    // that round's lead.
    let mut captures: Vec<RoundCapture> = Vec::new();
    let mut rounds_run = 0usize;

    // Why the loop terminated and the residual signal at that point. Default to
    // `MaxRounds`: if the loop runs to completion without an early break, it
    // exhausted the round budget. Early breaks overwrite these.
    let mut stop_reason = StopReason::MaxRounds;
    let mut residual_min_p_value: Option<f64> = None;

    // Residual peak of a threshold-stop round; not in `selected_ids`.
    let mut terminal_lead: Option<String> = None;

    // Prefix applied to every per-round log line so interleaved genome-wide
    // logs stay attributable to their locus. Empty for the single-region path.
    let ctx = match round_params.log_context.as_deref() {
        Some(c) => format!("[{c}] "),
        None => String::new(),
    };

    for round in 0..round_params.max_rounds {
        empiroar_core::cancel::check_cancelled()?;
        let round_started = Instant::now();
        info!(
            "{ctx}Round {round}/{}: running region {}:{}-{} GWAS conditioned on {} prior lead(s)",
            round_params.max_rounds - 1,
            interval.chromosome,
            interval.start_pos,
            interval.end_pos,
            conditioning.len(),
        );

        // Build a per-round GwasConfig scoped to this region with the current
        // cumulative conditioning covariates and in-memory result capture.
        let mut round_config = base.clone();
        round_config.regional_analyses = vec![interval.clone()];
        round_config.conditioning_covariates = conditioning.clone();
        round_config.return_results_in_memory = true;
        round_config.annotations.run_id = Some(RunId::parse(&format!("{run_id}-r{round}"))?);

        // Every per-run fixed cost inside `execute_gwas_analysis` is a per-round
        // cost here, so the open dataset and the LOCO offset cache are handed
        // in rather than rebuilt. The phenotype and covariate repositories are
        // path holders whose constructors do no I/O, so they are left alone.
        let results =
            crate::run::execute_gwas_analysis_with_shared_handles(round_config, handles.clone())?
                .unwrap_or_default();

        if results.is_empty() {
            warn!("{ctx}Round {round}: no association results in region; stopping conditioning",);
            stop_reason = StopReason::NoResults;
            break;
        }
        let n_tested = results
            .iter()
            .filter(|r| r.p_value.is_finite() && r.error_kind.is_none())
            .count();

        // Lead selection and summary assembly key on `variant_id` alone, so a
        // round that resolved to more than one phenotype or sample set would let
        // rows from different phenotypes/sample sets compete for the lead and
        // collide in the summary's per-id map (last row wins). Conditional
        // analysis is single-phenotype, single-sample-set by contract; fail fast
        // rather than silently produce a nonsensical decomposition.
        assert_single_target(&results, round)?;

        // Fisher's-exact results are never eligible as leads (in any round): FET
        // ignores covariates, so its p-value is not a covariate-adjusted
        // regression estimate. The pipeline uses a consistent regression test
        // type throughout, so an FET-only variant is never conditioned on.
        let lead = match select_lead(&results, &selected_ids) {
            Some(lead) => lead,
            None => {
                warn!("{ctx}Round {round}: no eligible lead; stopping conditioning");
                stop_reason = StopReason::NoEligibleLead;
                break;
            }
        };
        let lead_id = lead.variant_phenotype_pair.variant_id.clone();
        let lead_p = lead.p_value;

        // Threshold gates conditioning, not reporting: a failing lead is still
        // emitted (see [`crate::conditional`]) but not added to the covariate
        // set and does not increment `rounds_run`.
        let cleared_threshold = lead_p <= round_params.p_stop_threshold;

        let lead_z = z_score(lead).map(f64::abs).unwrap_or(f64::NAN);
        let capture = emit_round(EmitRoundArgs {
            repo,
            interval,
            dataset_sample_ids,
            results,
            lead_id: &lead_id,
            lead_p,
            lead_conditioned: cleared_threshold,
            round,
            phenotype_name,
            sample_set_id,
            locus_id,
            label_ld: round_params.label_ld,
            sink,
        })?;

        if cleared_threshold {
            info!(
                "{ctx}Round {round}: selected lead {lead_id} (p={lead_p:.3e}, |Z|={lead_z:.2}, \
                 rank={}) from {n_tested} variants in {:.2}s",
                capture.lead_rank,
                round_started.elapsed().as_secs_f64(),
            );
        } else {
            info!(
                "{ctx}Round {round}: lead {lead_id} p={lead_p:.3e} exceeds stop threshold {:.3e} \
                 ({n_tested} variants tested in {:.2}s); recording this terminal round and stopping",
                round_params.p_stop_threshold,
                round_started.elapsed().as_secs_f64(),
            );
        }

        captures.push(capture);

        if !cleared_threshold {
            stop_reason = StopReason::PStopThreshold;
            residual_min_p_value = Some(lead_p);
            terminal_lead = Some(lead_id);
            break;
        }

        rounds_run = round + 1;

        // Add this lead's dosage to the cumulative conditioning set.
        let cond = conditioning_covariate_for_variant(repo.as_ref(), &lead_id, dataset_sample_ids)?;
        conditioning.push(cond);
        selected_ids.push(lead_id);
    }

    // Assemble the trimmed summary: only lead variants (from any round) and
    // user-supplied variants of interest are reported, one row per (tracked
    // variant x round). This surfaces the p-value decay of each lead/VOI as
    // successive leads are conditioned out, annotated with each variant's LD R2
    // to the round's index lead — the raw material for interpreting the
    // region's association/LD structure. Every region variant remains available
    // in the per-round rows.
    let summary = assemble_summary(
        &captures,
        &selected_ids,
        terminal_lead.as_deref(),
        variants_of_interest,
        anchor_variant,
        phenotype_name,
    );

    Ok(RegionRoundData {
        summary,
        selected_leads: selected_ids,
        rounds_run,
        stop_reason,
        residual_min_p_value,
    })
}

/// Inputs to [`emit_round`], grouped to keep the call site readable and to stay
/// under the argument-count lint without disabling it.
struct EmitRoundArgs<'a> {
    repo: &'a ParquetGenotypeRepository,
    interval: &'a RegionalInterval,
    dataset_sample_ids: &'a [String],
    /// This round's full association results; moved into the returned capture.
    results: Vec<AssociationResult>,
    lead_id: &'a str,
    lead_p: f64,
    /// Whether this round's peak will be conditioned on (`is_lead` in the
    /// emitted rows). False for the threshold-stop residual.
    lead_conditioned: bool,
    round: usize,
    phenotype_name: &'a str,
    sample_set_id: &'a str,
    locus_id: &'a str,
    label_ld: bool,
    sink: &'a mut dyn PerRoundSink,
}

/// Build one round's full per-variant statistics, stream them to `sink`, and
/// return the [`RoundCapture`] for later summary assembly.
///
/// Shared emit path for conditioned rounds and the unconditioned residual
/// round. `lead_conditioned` is the only difference: it controls `is_lead` on
/// the streamed rows. Ranked rows go to the sink and are dropped; the caller
/// keeps only the [`RoundCapture`].
fn emit_round(args: EmitRoundArgs<'_>) -> Result<RoundCapture, Box<dyn Error>> {
    let EmitRoundArgs {
        repo,
        interval,
        dataset_sample_ids,
        results,
        lead_id,
        lead_p,
        lead_conditioned,
        round,
        phenotype_name,
        sample_set_id,
        locus_id,
        label_ld,
        sink,
    } = args;

    // Rank of the lead within this round by significance (0 = most
    // significant), used to populate `lead_round`.
    let lead_rank = results
        .iter()
        .filter(|r| r.p_value.is_finite() && r.error_kind.is_none())
        .filter(|r| r.p_value < lead_p)
        .count();

    // LD to the lead for every region variant (optional). Reused for both the
    // summary rows and the per-round rows.
    let r2_by_variant = if label_ld {
        compute_region_r2(repo, interval, lead_id, dataset_sample_ids.len() as u32)?
    } else {
        std::collections::HashMap::new()
    };

    // Build this round's full per-variant statistics (ranked by significance)
    // and stream them straight to the sink, then drop them. Nothing accumulates
    // across rounds here: peak memory is one round's rows regardless of how many
    // rounds run or how large the region is.
    let mut ranked: Vec<&AssociationResult> = results
        .iter()
        .filter(|r| r.p_value.is_finite() && r.error_kind.is_none())
        .collect();
    ranked.sort_by(|a, b| {
        a.p_value
            .partial_cmp(&b.p_value)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut round_rows: Vec<PerRoundRow> = ranked
        .iter()
        .map(|result| {
            let variant_id = &result.variant_phenotype_pair.variant_id;
            let r2 = r2_by_variant.get(variant_id).copied();
            PerRoundRow::from_result(
                result,
                sample_set_id,
                locus_id,
                round,
                phenotype_name,
                lead_id,
                r2,
            )
        })
        .collect();
    if !lead_conditioned {
        for row in &mut round_rows {
            row.is_lead = false;
        }
    }
    sink.on_round(round, &round_rows)?;

    Ok(RoundCapture {
        round,
        lead_id: lead_id.to_string(),
        lead_rank,
        results,
        r2_by_variant,
    })
}

/// One executed conditioning round's retained state, used to assemble the
/// trimmed summary after the round loop completes.
struct RoundCapture {
    /// Zero-based round index (0 = unconditioned).
    round: usize,
    /// The variant selected as this round's lead / index variant.
    lead_id: String,
    /// Rank of the lead within this round by significance (0 = most
    /// significant among finite, non-errored results).
    lead_rank: usize,
    /// Full association results for every region variant in this round.
    results: Vec<AssociationResult>,
    /// LD `R2` of every region variant to this round's lead (empty when LD
    /// labeling is disabled).
    r2_by_variant: std::collections::HashMap<String, f64>,
}

/// Assemble the trimmed conditional summary from per-round captures.
///
/// Tracked variants are conditioned leads (`selected_ids`), the unconditioned
/// residual peak (`terminal_lead`, when stopping on the p-value threshold), and
/// variants of interest — one row per (tracked variant × executed round).
/// `is_lead` is true only for ids in `selected_ids` in the round they were
/// chosen. The residual peak is still the round's `index_variant`. See
/// [`crate::conditional`].
fn assemble_summary(
    captures: &[RoundCapture],
    selected_ids: &[String],
    terminal_lead: Option<&str>,
    variants_of_interest: &[String],
    anchor_variant: Option<&str>,
    phenotype_name: &str,
) -> ConditionalSummary {
    use std::collections::HashSet;

    // Deterministic tracked order: conditioned leads in selection order, then
    // the terminal round's sub-threshold lead, then VOIs (and the anchor
    // variant) not already tracked, in input order.
    let voi_set: HashSet<&str> = variants_of_interest
        .iter()
        .map(String::as_str)
        .chain(anchor_variant)
        .collect();
    let mut tracked: Vec<String> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for id in selected_ids {
        if seen.insert(id.as_str()) {
            tracked.push(id.clone());
        }
    }
    if let Some(terminal) = terminal_lead {
        if seen.insert(terminal) {
            tracked.push(terminal.to_string());
        }
    }
    for id in variants_of_interest {
        if seen.insert(id.as_str()) {
            tracked.push(id.clone());
        }
    }
    if let Some(anchor) = anchor_variant {
        if seen.insert(anchor) {
            tracked.push(anchor.to_string());
        }
    }

    let selected_set: HashSet<&str> = selected_ids.iter().map(String::as_str).collect();
    let mut summary = ConditionalSummary::new();
    // One capture per emitted round, including a terminal round whose peak
    // was not conditioned on. This is the count the sidecar reports.
    summary.rounds_emitted = captures.len();
    for capture in captures {
        // Index this round's results by variant id for O(1) tracked lookup.
        let by_id: std::collections::HashMap<&str, &AssociationResult> = capture
            .results
            .iter()
            .map(|r| (r.variant_phenotype_pair.variant_id.as_str(), r))
            .collect();
        for variant_id in &tracked {
            let Some(result) = by_id.get(variant_id.as_str()) else {
                continue;
            };
            if !result.p_value.is_finite() || result.error_kind.is_some() {
                continue;
            }
            let is_index = variant_id == &capture.lead_id;
            let is_lead = is_index && selected_set.contains(variant_id.as_str());
            let is_voi = voi_set.contains(variant_id.as_str());
            let r2 = capture.r2_by_variant.get(variant_id).copied();
            summary.push(ConditionalSummaryRow::from_result(
                result,
                phenotype_name,
                capture.round,
                is_lead,
                is_voi,
                if is_lead {
                    Some(capture.lead_rank)
                } else {
                    None
                },
                &capture.lead_id,
                r2,
            ));
        }
    }
    summary
}

/// Compute LD `R2` between `lead_id` and every variant in the region.
fn compute_region_r2(
    repo: &ParquetGenotypeRepository,
    interval: &RegionalInterval,
    lead_id: &str,
    total_samples: u32,
) -> Result<std::collections::HashMap<String, f64>, Box<dyn Error>> {
    let lead = repo
        .get_by_variant_id(lead_id)
        .map_err(|e| -> Box<dyn Error> { format!("failed to load lead {lead_id}: {e}").into() })?
        .ok_or_else(|| -> Box<dyn Error> {
            format!("lead variant not found for LD labeling: {lead_id}").into()
        })?;
    let (lh, la, lm) = cardinalities(&lead);

    let mut map = std::collections::HashMap::new();
    let iter = repo
        .stream_by_position(
            &interval.chromosome,
            interval.start_pos as u64,
            interval.end_pos as u64,
        )
        .map_err(|e| -> Box<dyn Error> {
            format!("failed to stream region for LD labeling: {e}").into()
        })?;
    for batch in iter {
        let batch = batch
            .map_err(|e| -> Box<dyn Error> { format!("region stream batch error: {e}").into() })?;
        for genotype in &batch {
            let (h, a, m) = cardinalities(genotype);
            let r2 = empiroar_core::roaring_bit_counts::calculate_r2_cached(
                &lead,
                lh,
                la,
                lm,
                genotype,
                h,
                a,
                m,
                total_samples,
            );
            map.insert(genotype.variant_id.clone(), r2);
        }
    }
    Ok(map)
}

fn cardinalities(genotype: &ETXRoaringGenotype) -> (u64, u64, u64) {
    (
        genotype.hets.cardinality(),
        genotype.encoded_homs.cardinality(),
        genotype.missings.cardinality(),
    )
}

/// Streaming per-round parquet sink for the single-region `gwas-conditional`
/// command. Wraps a lazily-opened [`PerRoundParquetWriter`], appending each
/// round as one row group as it arrives so nothing accumulates across rounds.
struct PerRoundParquetSink {
    writer: PerRoundParquetWriter,
    wrote: bool,
}

impl PerRoundParquetSink {
    fn new(uri: &str, storage: std::sync::Arc<dyn empiroar_storage::StorageBackend>) -> Self {
        Self {
            writer: PerRoundParquetWriter::new(uri, storage),
            wrote: false,
        }
    }

    /// Close the underlying writer, returning whether any round was written.
    fn finish(self) -> Result<bool, Box<dyn Error>> {
        let wrote = self.wrote;
        self.writer.finish()?;
        Ok(wrote)
    }
}

impl PerRoundSink for PerRoundParquetSink {
    fn on_round(&mut self, _round: usize, rows: &[PerRoundRow]) -> Result<(), Box<dyn Error>> {
        if rows.is_empty() {
            return Ok(());
        }
        self.writer.append_round(rows)?;
        self.wrote = true;
        Ok(())
    }
}

/// Streaming per-round TSV sink for the single-region `gwas-conditional`
/// command. Writes one file per round (`per_round_{pheno}_{chr}_{start}_round{n}.tsv`)
/// the moment the round arrives, so the full region statistics never buffer
/// across rounds. A debugging convenience specific to this command.
struct PerRoundTsvSink {
    layout: ConditionalOutputLayout,
    naming: RegionNaming,
}

impl PerRoundTsvSink {
    fn new(layout: ConditionalOutputLayout, naming: RegionNaming) -> Self {
        Self { layout, naming }
    }

    const HEADER: &'static str = "variant_id\tp_value\tbeta\tstandard_error\tZ\tcondition_num\tis_lead\tindex_variant\tR2\tregression_type";

    /// Serialize one round's rows. Kept separate from the write so the format is
    /// testable without a destination.
    fn to_tsv(rows: &[PerRoundRow]) -> String {
        use std::fmt::Write;

        let mut out = String::new();
        out.push_str(Self::HEADER);
        out.push('\n');
        for row in rows {
            let r2 = row.r2.map(|v| v.to_string()).unwrap_or_default();
            let _ = writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                row.variant_id,
                row.p_value,
                row.beta,
                row.standard_error,
                row.z,
                row.condition_num,
                row.is_lead,
                row.index_variant,
                r2,
                row.regression_type
            );
        }
        out
    }
}

impl PerRoundSink for PerRoundTsvSink {
    fn on_round(&mut self, round: usize, rows: &[PerRoundRow]) -> Result<(), Box<dyn Error>> {
        let uri = self.layout.per_round_tsv(&self.naming, round);
        write_text(&uri, &Self::to_tsv(rows), self.layout.storage())
    }
}

/// Reject a round whose results span more than one phenotype or sample set.
///
/// The conditional pipeline (lead selection, summary assembly, output naming)
/// operates on `variant_id` alone. If the inherited base GWAS config resolves to
/// multiple phenotypes or sample sets, rows for the same variant from different
/// phenotypes/sample sets would compete during lead selection and overwrite each
/// other in the summary's `by_id` map. Guard against that here rather than
/// producing a silently incorrect decomposition.
fn assert_single_target(results: &[AssociationResult], round: usize) -> Result<(), Box<dyn Error>> {
    use std::collections::BTreeSet;

    let phenotypes: BTreeSet<&str> = results
        .iter()
        .map(|r| r.variant_phenotype_pair.phenotype_id.as_ref())
        .collect();
    let sample_sets: BTreeSet<&str> = results.iter().map(|r| r.sample_set_id.as_ref()).collect();

    if phenotypes.len() > 1 {
        return Err(format!(
            "conditional analysis requires a single phenotype, but round {round} resolved to {}: {}. \
             Restrict the base GWAS config to one phenotype (e.g. --phenotypes <ID>).",
            phenotypes.len(),
            phenotypes.into_iter().collect::<Vec<_>>().join(", ")
        )
        .into());
    }
    if sample_sets.len() > 1 {
        return Err(format!(
            "conditional analysis requires a single sample set, but round {round} resolved to {}: {}. \
             Restrict the base GWAS config to one sample set (e.g. a single --sample-set).",
            sample_sets.len(),
            sample_sets.into_iter().collect::<Vec<_>>().join(", ")
        )
        .into());
    }
    Ok(())
}

fn phenotype_label(base: &GwasConfig) -> String {
    base.phenotype_plan
        .requested()
        .and_then(|ids| ids.first().cloned())
        .unwrap_or_else(|| "phenotype".to_string())
}

/// Collect the identity pieces [`ConditionalOutputLayout`] names this region's
/// artifacts from. Separate from [`run_region`] so the mapping — in particular
/// the `"region"` default for an unlabeled run — is assertable without a live
/// GWAS.
fn region_naming(
    config: &ConditionalGwasConfig,
    interval: &RegionalInterval,
    phenotype_name: &str,
    run_id: &str,
) -> RegionNaming {
    RegionNaming {
        label: config
            .region_label
            .as_deref()
            .unwrap_or("region")
            .to_string(),
        phenotype_name: phenotype_name.to_string(),
        chromosome: interval.chromosome.clone(),
        start_pos: interval.start_pos,
        end_pos: interval.end_pos,
        run_id: run_id.to_string(),
    }
}

fn region_key(interval: &RegionalInterval, label: Option<&str>) -> String {
    match label {
        Some(label) => format!(
            "{}_{}_{}_{}",
            label, interval.chromosome, interval.start_pos, interval.end_pos
        ),
        None => format!(
            "{}_{}_{}",
            interval.chromosome, interval.start_pos, interval.end_pos
        ),
    }
}

#[cfg(test)]
mod lifecycle_tests;
#[cfg(test)]
mod remote_output_acceptance_tests;
#[cfg(test)]
mod stepwise_base_tests;
#[cfg(test)]
mod tests;
