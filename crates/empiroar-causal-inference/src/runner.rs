//! The pairwise-MR stage: what turns the seams into a run that writes results.
//!
//! Orchestration only. [`run_pairwise_mr`] resolves the pair policy, validates the
//! trait ids that policy will write, resolves the configured methods, opens the result
//! tables, fans the exposure axis across the `rayon` pool through the private
//! `exposure` module, stages each write group's rows one batch per outcome partition,
//! then drains the error ledger into a metadata sidecar. The analysis itself — screen,
//! harmonize, select, fit — lives in that module; the write path in [`sink`].
//!
//! # One entry point per topology
//!
//! This module exposes the **pairwise** topology: one exposure against one outcome, one
//! dataset per pair, one estimate row per (pair, method). The method axis inside it is
//! genuinely plural — [`PairwiseMrConfig::methods`] resolves any number of registered
//! [`Univariable`](crate::registry::MethodKind::Univariable) methods and every pair is
//! fitted by each — but the *topology* is one shape, and the crate's other two seams
//! are different shapes rather than variants of this one:
//!
//! | seam | what it needs that this stage has not got | its stage |
//! |---|---|---|
//! | [`MultiEnvMrEstimator`](crate::estimator::MultiEnvMrEstimator) | several heterogeneous datasets per pair: a second source axis | `run_multi_environment_mr` |
//! | [`CausalNetworkEstimator`](crate::network::CausalNetworkEstimator) | the whole K x K estimate matrix *this* stage writes | `run_causal_network` |
//!
//! Neither exists yet, and a method naming one is refused with the stage that will
//! drive it, in one place the two rejection sites share. The alternative shape, one runner
//! with a topology switch, is not what this workspace does: `empiroar-ld` ships
//! `run_ld_prune` and `run_ld_clump`, `empiroar-convert` ships `run_convert` and
//! `run_export`. Two analyses, two entry points, two configs, one crate. What they
//! share is factored — here that is [`CausalRunConfig`], the ledger, and `stage`'s
//! run identities and timing — and what differs is a separate function rather than an
//! enum arm inside one.
//!
//! What is *per stage* rather than shared is easy to get wrong, because three of them
//! look shared and are not: the sidecar's filename and discriminant (two stages under
//! one run id would overwrite each other — `stage`), the tables the write-mode
//! preflight claims (a stage that claims a table it cannot write blocks the stage that
//! can — [`sink`]), and the payload plus the work unit the ledger keys on
//! (`metadata`, `work_unit`).
//!
//! # The single choke point
//!
//! `validate_trait_ids(OUTCOME_ID, ..)` runs **once, before anything is read**. Trait
//! ids become Hive partition values and the writer refuses anything outside
//! `[A-Za-z0-9._-]`, which a GWAS `phenotype_id` is under no obligation to be —
//! `empiroar-gwas`'s own preflight cites `"Body mass index (BMI)"`. The writer would
//! catch it, but at the *first write*, after O(K²) pair fits. Validating up front costs
//! a charset scan per id.
//!
//! It validates the ids the **plan** writes rather than every source's id, which is a
//! narrowing the pair policy forced and an improvement on its own terms: an id only has
//! to be a legal partition value if the run writes it, so refusing a run because an
//! unused source carries an awkward name was a false rejection. The plan is therefore
//! resolved first — it is also the cheapest check, and a mistyped trait id in a policy
//! is the likeliest operator mistake of the three.
//!
//! [`ExposureWorkUnit::new`](crate::fanout::ExposureWorkUnit::new) already covers the
//! exposure side once per exposure; this covers the outcome side once per run, and it
//! is the choke point for the outcome side: nothing else holds the whole trait list
//! at one place before any compute.
//!
//! # Parallelism: one axis, and why
//!
//! **`rayon` over exposures only. Nothing inside a pair may enter the pool.**
//!
//! The outer axis is embarrassingly parallel — each
//! [`ExposureWorkUnit`](crate::fanout::ExposureWorkUnit) owns its
//! candidate set and its LD matrix and shares nothing mutable — and it is wide: at the
//! target workload it is 15,000 tasks against tens of cores. There is no throughput
//! left for a second level to find, and a nested `par_iter` inside a pair would spend
//! rayon's work-stealing overhead subdividing milliseconds while the outer axis already
//! saturates every worker. Worse, it would make peak memory a function of the pool
//! width squared: one live work unit per outer task is what bounds the run's footprint
//! to "one exposure's candidates plus one outcome's rows".
//!
//! The rule is written here rather than left implicit because the natural place to
//! reach for it — `par_iter` over methods, or over instruments in a bootstrap — is
//! inside a pair, and the cost of getting it wrong is not a wrong answer but a run
//! that is slower and unboundedly hungrier for no reason.
//!
//! # Why write groups exist at all
//!
//! The parallel axis is the exposure and the partition axis is the outcome, so rows
//! accumulated per task span every partition. [`sink`] carries the measurement; the
//! consequence here is that the exposure axis is processed in chunks, each chunk joined
//! before its rows are staged. Every shape a screened run produces is a single chunk,
//! so the barrier is usually the one the run already has at its end.

mod config;
mod exposure;
mod inputs;
mod metadata;
mod pairs;
mod parameter_report;
mod run_config;
pub mod sink;
mod stage;
mod tallies;
mod work_unit;

use std::sync::Arc;
use std::time::{Duration, Instant};

use empiroar_runtime::resource_profile::{ResourceProfileConfig, ResourceProfileSession};
use empiroar_runtime::run_errors::ErrorLedger;
use empiroar_runtime::run_metadata::{
    EnvelopeErrorTotals, RunMetadataError, RunReport, RunSession,
};
use empiroar_runtime::span_block;
use empiroar_storage::{partition_columns, WriteMode};
use rayon::prelude::*;

use crate::error::CausalError;
use crate::registry::{resolve_mr_method, MethodKind};
use crate::results::validate_trait_ids;
use crate::screen::TraitCorrelationIndex;

pub use config::{DeclineRecording, PairwiseMrConfig, DEFAULT_INSTRUMENT_P_THRESHOLD};
pub use inputs::{PairwiseMrInputSource, PairwiseMrInputs};
pub use metadata::{
    InstrumentAllowlistSummary, PairwiseMrAnalysisMetadata, PairwiseMrErrorSummary,
};
pub use pairs::{PairPlan, PairPolicy};
pub use parameter_report::{
    parameter_report, MrInputPaths, MrInvocation, DOCUMENTED_NON_CLAP, REPORT_ALLOWLIST,
};
pub use run_config::CausalRunConfig;
pub use sink::WriteTallies;
pub use stage::{CausalErrorSummary, CausalTiming, ALL_STAGES, PAIRWISE_MR_STAGE};
pub use tallies::{AllowlistMatches, CausalCounts, CausalTallies};
pub use work_unit::CausalWorkUnit;

use exposure::{fit_exposure, ResolvedMethod, RunContext};
use metadata::{
    failed_pairwise_mr_payload, pairwise_mr_payload, PairwiseMrMetadataInput,
    PairwiseMrOutputSummary,
};
use sink::{exposures_per_write_group, PairRows, PairwiseResultSink};

/// What a completed run reports to its caller.
///
/// Deliberately more than the row counts. A caller who cannot see
/// `counts.declined` cannot tell a run that found nothing from a run that was
/// screened down to nothing, and a caller who cannot see `write.staged_files` cannot
/// tell a healthy write path from the amplification bug pheno-assoc measured. Both are
/// on the summary as well as in the sidecar so a programmatic caller does not have to
/// read a file back.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PairwiseMrSummary {
    pub run_id: String,
    /// Exposure trait ids, in the order the run fanned them out.
    ///
    /// Separate from [`Self::outcome_ids`] because a [`PairPolicy`] can make them
    /// different lists. They are the same list, in the same order, under
    /// [`PairPolicy::FullGrid`].
    pub exposure_ids: Vec<String>,
    /// Outcome trait ids, which are the partition values the run wrote.
    pub outcome_ids: Vec<String>,
    /// Ordered pairs the resolved plan asked for, self pairs included.
    ///
    /// The denominator [`Self::pairs_accounted_for`] reconciles against. Carried rather
    /// than derived, because only [`PairPlan`] knows it: for a ragged
    /// [`ExplicitPairs`](PairPolicy::ExplicitPairs) plan it is not a product of the two
    /// axis lengths.
    pub n_pairs: usize,
    /// Rows written and the staged files behind them.
    pub write: WriteTallies,
    /// Pair accounting. See `tallies` for the identity these close.
    pub counts: CausalCounts,
    /// Per-error-kind counts drained from the ledger, keyed by serde name.
    ///
    /// Work-unit counts for failures and diagnostics, row counts for exceptions —
    /// which is the ledger's own convention, and the reason `counts.declined` exists
    /// beside this rather than being read out of it.
    pub error_counts: std::collections::HashMap<String, u64>,
}

impl PairwiseMrSummary {
    /// Whether every pair the plan asked for is explained by exactly one outcome.
    ///
    /// A run where this is false lost pairs somewhere, which is the crate's "every pair
    /// is accounted for" invariant failing. Exposed rather than only asserted in tests
    /// so a caller can check it on a real run, where the interesting failures live.
    ///
    /// `estimates` and `failed_fits` are per (pair, method), so they are divided by the
    /// method count to recover pairs — a division, not a count, because a multivariable
    /// fit emits one row per exposure and the pair grid does not care. Everything else
    /// is already per pair, including
    /// [`pairs_abandoned`](CausalCounts::pairs_abandoned): an exposure that failed
    /// before producing any pair contributes its own outcome count, which is why this
    /// does not multiply a failure count by a panel width. A policy's grid need not
    /// be rectangular, so there is no single width to multiply by.
    pub fn pairs_accounted_for(&self, n_methods: usize) -> bool {
        let methods = n_methods.max(1);
        let fitted_pairs = (self.counts.estimates + self.counts.failed_fits).div_ceil(methods);
        let explained = fitted_pairs
            + self.counts.declined
            + self.counts.self_pairs_skipped
            + self.counts.pairs_abandoned;
        explained >= self.n_pairs
    }
}

/// Run the pairwise-MR stage to completion.
///
/// `run` is the plumbing every causal stage shares and `config` is this stage's own
/// knobs; they are separate arguments rather than nested so a caller driving two stages
/// under one run id holds one [`CausalRunConfig`] instead of two copies that can
/// disagree about where stage one wrote. See `run_config`.
///
/// Unsupported write modes are refused before any session or input is opened.
/// The run session then opens and `load_inputs` runs inside it, so a repeated run id
/// is refused before any input is opened and a failure loading one is recorded as
/// `status=failed`. After that, the order of the next four steps is the load-bearing
/// part: the pair policy is resolved, the ids it will write are validated, the methods
/// are resolved, and the output roots are checked against the write mode — all before
/// a single source is read. Each of those failures is cheap now and expensive later,
/// and the last one is why a run that would have collided with an existing output does
/// not spend hours discovering it.
///
/// `run` supplies output and lifecycle policy, `config` defines the pairwise
/// analysis, and `load_inputs` constructs its sources only after validation.
pub fn run_pairwise_mr<S, E>(
    run: &CausalRunConfig,
    config: &PairwiseMrConfig,
    load_inputs: impl FnOnce() -> Result<S, E>,
) -> Result<PairwiseMrSummary, E>
where
    S: PairwiseMrInputSource,
    E: From<CausalError> + From<RunMetadataError>,
{
    run_pairwise_mr_with_paths(
        run,
        config,
        &parameter_report::MrInputPaths::default(),
        load_inputs,
    )
}

/// [`run_pairwise_mr`] with the input paths the facade resolved.
///
/// The occurrence set and source live on `run`. A constructed config keeps
/// them empty, so every report entry is default or derived. Paths that the
/// caller did not supply are recorded as null inputs.
///
/// `run` supplies output and lifecycle policy, `config` defines the analysis,
/// `paths` records input provenance, and `load_inputs` constructs the sources.
/// Unsupported modes are refused before reporting, session creation, or loading.
pub fn run_pairwise_mr_with_paths<S, E>(
    run: &CausalRunConfig,
    config: &PairwiseMrConfig,
    paths: &parameter_report::MrInputPaths,
    load_inputs: impl FnOnce() -> Result<S, E>,
) -> Result<PairwiseMrSummary, E>
where
    S: PairwiseMrInputSource,
    E: From<CausalError> + From<RunMetadataError>,
{
    let write_mode = sink::admit_write_mode(run.write_mode)?;
    let report = parameter_report::parameter_report(run, config, paths)
        .map_err(|error| CausalError::Output(format!("pairwise MR parameter report: {error}")))?;
    let opened = RunSession::open(
        PAIRWISE_MR_STAGE,
        run.annotations.clone(),
        run.output_root(),
        write_mode,
    );
    let session = match opened {
        Ok(session) => session,
        Err(error) => {
            report.log(
                "experimental-mr",
                run.annotations.run_id.as_ref().map(|id| id.as_str()),
            );
            return Err(error.into());
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("experimental-mr", Some(session.run_id().as_str()));
    let run = run.clone();
    let config = config.clone();
    session.run(
        |session| {
            let source = load_inputs()?;
            Ok(run_pairwise_mr_body(
                &run,
                &config,
                &source.inputs(),
                session.run_id().as_str(),
                write_mode,
            )?)
        },
        || failed_pairwise_mr_payload(&run, &config),
    )
}

/// The interval the profiler samples. A non-positive or non-finite value is
/// the built-in 10s. A positive value below 0.1s is raised to 0.1s.
pub(crate) fn clamped_profile_interval(interval: f64) -> f64 {
    if interval.is_finite() && interval > 0.0 {
        interval.max(0.1)
    } else {
        10.0
    }
}

fn run_pairwise_mr_body(
    run: &CausalRunConfig,
    config: &PairwiseMrConfig,
    inputs: &PairwiseMrInputs<'_>,
    run_id: &str,
    write_mode: WriteMode,
) -> Result<(PairwiseMrSummary, RunReport<PairwiseMrAnalysisMetadata>), CausalError> {
    let run_start = Instant::now();

    // Ids come from the sources themselves, so there is no second list to disagree with
    // them. The policy names ids from *this* list and nothing else, which is what makes
    // a typo a rejection rather than a smaller grid.
    let trait_ids: Vec<Arc<str>> = inputs
        .sources
        .iter()
        .map(|source| Arc::from(source.trait_id()))
        .collect();
    if trait_ids.is_empty() {
        return Err(CausalError::Output(
            "no summary-statistic sources were supplied, so there is no trait panel".to_string(),
        ));
    }
    let plan = PairPlan::resolve(&config.pairs, &trait_ids)?;

    // THE CHOKE POINT, narrowed to the ids the plan actually writes. Outcome ids become
    // Hive partition values; exposure ids become a file column in all three tables and
    // are validated by `ExposureWorkUnit::new` as well — but that is after the
    // exposure's own scan and load, so checking here is what makes it free.
    validate_trait_ids(partition_columns::OUTCOME_ID, &plan.outcome_ids(&trait_ids))?;
    validate_trait_ids(
        partition_columns::EXPOSURE_ID,
        &plan.exposure_ids(&trait_ids),
    )?;

    let methods = resolve_methods(config)?;
    // Resolved once: `requires_ld` is a property of the configured methods and
    // selectors, not of a pair, and asking per exposure would re-derive a run constant
    // K times.
    let needs_ld =
        inputs.selectors.requires_ld() || methods.iter().any(|method| method.handle.requires_ld());

    let resource_session = ResourceProfileSession::start(ResourceProfileConfig {
        enabled: run.resource_profile_enabled,
        interval: Duration::from_secs_f64(clamped_profile_interval(
            run.resource_profile_interval_seconds,
        )),
        output_timeseries_path: run.resource_profile_output_timeseries.clone(),
    });

    let sink = PairwiseResultSink::new(
        &run.output_path,
        run.staging_dir.as_deref(),
        run_id,
        write_mode,
        &plan.outcome_ids(&trait_ids),
        run.effective_num_threads(),
    )?;

    let ledger: exposure::CausalLedger = ErrorLedger::new(None);
    let tallies = CausalTallies::default();
    let context = RunContext {
        config,
        inputs,
        methods: &methods,
        plan: &plan,
        needs_ld,
        screen: config.effective_pair_screen(),
        correlation: inputs.trait_correlation.map(TraitCorrelationIndex::new),
        trait_ids: &trait_ids,
        ledger: &ledger,
        tallies: &tallies,
    };

    let fit_start = Instant::now();
    let mut write = WriteTallies::default();
    let fit_outcome = span_block!("empiroar.causal.fit", {
        fan_out_exposures(&context, &sink, &mut write)
    });
    // Staging is aborted before the error propagates, so a failed run does not leave a
    // background writer thread and a staging directory behind. `finalize` after an
    // error is a no-op on the repository's side, so this cannot mask the real failure.
    if let Err(err) = fit_outcome {
        let _ = sink.abort();
        resource_session.abort();
        return Err(err);
    }
    let fit_seconds = fit_start.elapsed().as_secs_f64();

    // A supplied allowlist that matched nothing anywhere is a spelling mismatch, not a
    // result. Checked here rather than per exposure because one trait whose instruments
    // are all absent is legitimate; a whole panel is not. Failing loudly is the point:
    // the alternative is the run this check exists to stop, which writes valid empty
    // tables and exits zero. Staged output is released the same way the fit-error path
    // above releases it, so no writer thread outlives the failure.
    let allowlist_matches = tallies.allowlist_snapshot();
    if let Some(allowlist) = inputs.instrument_allowlist {
        // Guarded on the allowlist having actually been consulted somewhere. An exposure
        // whose discovery scan found nothing returns before the allowlist is reached, so
        // without this guard a run where *nothing* was significant would fail blaming the
        // allowlist's spelling for an empty GWAS tree.
        let consulted = allowlist_matches.exposures_with_matches
            + allowlist_matches.exposures_with_zero_matches;
        if consulted > 0 && allowlist_matches.exposures_with_matches == 0 {
            let _ = sink.abort();
            resource_session.abort();
            return Err(CausalError::InstrumentAllowlist(format!(
                "no exposure matched any of the {} allowlisted variants over {} \
                 exposures; variant ids are matched by string equality and empiroar \
                 does not normalize the 'chr' prefix, so check that the allowlist's ids \
                 are spelled as this GWAS tree spells them",
                allowlist.n_entries(),
                allowlist.n_exposures()
            )));
        }
    }

    let write_start = Instant::now();
    span_block!("empiroar.causal.finalize", {
        sink.finalize()?;
    });
    let write_seconds = write_start.elapsed().as_secs_f64();
    // Read after `finalize`, so the count is populated rather than zero.
    write.staged_files = sink.staged_files();

    let counts = tallies.snapshot();
    let error_summary = ledger.drain_into_summary();
    let error_counts = kind_counts(&error_summary);
    let resource_outcome = resource_session.finish();

    let exposure_ids: Vec<String> = plan
        .exposure_ids(&trait_ids)
        .iter()
        .map(|id| id.to_string())
        .collect();
    let outcome_ids: Vec<String> = plan
        .outcome_ids(&trait_ids)
        .iter()
        .map(|id| id.to_string())
        .collect();

    let error_totals = EnvelopeErrorTotals::from(&error_summary.totals);
    let payload = pairwise_mr_payload(PairwiseMrMetadataInput {
        run,
        config,
        n_traits: trait_ids.len(),
        exposure_ids: exposure_ids.clone(),
        outcome_ids: outcome_ids.clone(),
        n_pairs_planned: plan.n_pairs(),
        trait_correlation_supplied: inputs.trait_correlation.is_some(),
        instrument_allowlist: inputs.instrument_allowlist.map(|allowlist| {
            InstrumentAllowlistSummary {
                n_entries: allowlist.n_entries(),
                n_exposures_covered: allowlist.n_exposures(),
                matches: allowlist_matches,
            }
        }),
        ld_consulted: needs_ld,
        outputs: PairwiseMrOutputSummary {
            estimate_rows: write.estimate_rows,
            instrument_rows: write.instrument_rows,
            staged_files: write.staged_files,
        },
        counts,
        timing: CausalTiming {
            total_seconds: run_start.elapsed().as_secs_f64(),
            fit_seconds,
            write_seconds,
        },
        error_summary,
    });
    let report = RunReport::ok(payload)
        .with_resource_profile(resource_outcome.summary)
        .with_error_totals(Some(error_totals));

    let summary = PairwiseMrSummary {
        run_id: run_id.to_string(),
        exposure_ids,
        outcome_ids,
        n_pairs: plan.n_pairs(),
        write,
        counts,
        error_counts,
    };
    Ok((summary, report))
}

/// The exposure fan-out: one write group at a time, `rayon` within each.
///
/// A group's tasks are joined before its rows are staged, which is what makes each
/// `store_batch` single-partition. `collect` into a `Result` short-circuits on the
/// first pair-independent failure, which is the behaviour the taxonomy asks for: an
/// error that reached this level is one [`exposure`]'s rules classified as not being
/// about a pair.
fn fan_out_exposures(
    context: &RunContext<'_>,
    sink: &PairwiseResultSink,
    write: &mut WriteTallies,
) -> Result<(), CausalError> {
    let plan = context.plan;
    let n_exposures = plan.exposures().len();
    // Both axes come from the plan, not the panel: the budget bounds the pairs a group
    // holds in memory, and a plan sweeping 3 outcomes holds 3 per exposure however wide
    // the panel is.
    let n_slots = plan.n_outcome_slots();
    let group_width = exposures_per_write_group(n_exposures, n_slots);

    // Indices into the plan's exposure axis, which is what `fit_exposure` takes.
    for group in (0..n_exposures).collect::<Vec<usize>>().chunks(group_width) {
        empiroar_core::cancel::check_cancelled()?;
        // The one and only `par_iter` in this crate. See the module docs.
        let fitted: Vec<PairRows> = group
            .par_iter()
            .map(|&exposure_index| {
                empiroar_core::cancel::check_cancelled()?;
                fit_exposure(context, exposure_index)
            })
            .collect::<Result<Vec<PairRows>, CausalError>>()?;

        let produced_estimates: usize = fitted.iter().map(PairRows::n_estimates).sum();
        let produced_instruments: usize = fitted.iter().map(PairRows::n_instruments).sum();
        let (staged_estimates, staged_instruments) = sink.stage_group(fitted, n_slots)?;
        debug_assert_eq!(
            (produced_estimates, produced_instruments),
            (staged_estimates, staged_instruments),
            "the merge must stage every row it was handed; a row lost here is a pair \
             silently missing from the output"
        );
        write.estimate_rows += staged_estimates;
        write.instrument_rows += staged_instruments;
    }
    Ok(())
}

/// Resolve the configured method ids, rejecting the seams this stage cannot drive.
///
/// Rejected here rather than only at dispatch, so a run whose method list names a
/// network method fails before reading anything instead of after the first pair. The
/// dispatch arm stays as well: it is what makes a *new* seam added to the registry a
/// compile-time obligation rather than a silently empty output. Both reach for the same
/// [`exposure::unsupported_kind`], so the stage a rejected method is sent to is stated
/// once.
///
/// This returns one flat list because this stage drives one kind. When a second stage
/// lands, the shape that fits is this function returning the resolved methods *grouped*
/// by kind and each stage taking its own bucket — not this function growing a mode
/// argument.
fn resolve_methods(config: &PairwiseMrConfig) -> Result<Vec<ResolvedMethod>, CausalError> {
    if config.methods.is_empty() {
        return Err(CausalError::Output(
            "no methods were configured, so the run would fit nothing".to_string(),
        ));
    }
    let mut resolved = Vec::with_capacity(config.methods.len());
    for method_id in &config.methods {
        let descriptor = resolve_mr_method(method_id)?;
        let handle = descriptor.build(&config.method_params)?;
        if descriptor.kind != MethodKind::Univariable {
            return Err(exposure::unsupported_kind(
                descriptor.method_id,
                descriptor.kind,
            ));
        }
        resolved.push(ResolvedMethod { descriptor, handle });
    }
    Ok(resolved)
}

/// Flatten the drained summary's three per-kind maps into one.
///
/// The units differ by disposition — rows for exceptions, work units for failures and
/// diagnostics — and that is the ledger's own convention rather than something to
/// normalize here. It is why [`CausalCounts::declined`] carries the pair count
/// separately.
fn kind_counts(summary: &PairwiseMrErrorSummary) -> std::collections::HashMap<String, u64> {
    let mut counts = std::collections::HashMap::new();
    for source in [
        &summary.totals.exceptions_per_kind,
        &summary.totals.failures_per_kind,
        &summary.totals.diagnostics_per_kind,
    ] {
        for (kind, count) in source {
            *counts.entry(kind.clone()).or_insert(0) += count;
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_with(methods: &[&str]) -> PairwiseMrConfig {
        PairwiseMrConfig {
            methods: methods.iter().map(|m| m.to_string()).collect(),
            ..PairwiseMrConfig::default()
        }
    }

    /// A summary over `n_pairs` planned pairs with `counts`, so the accounting tests
    /// state the identity rather than the struct.
    fn summary_over(n_pairs: usize, counts: CausalCounts) -> PairwiseMrSummary {
        PairwiseMrSummary {
            run_id: "r".to_string(),
            exposure_ids: Vec::new(),
            outcome_ids: Vec::new(),
            n_pairs,
            write: WriteTallies::default(),
            counts,
            error_counts: Default::default(),
        }
    }

    #[test]
    fn the_registered_univariable_method_resolves() {
        let resolved = resolve_methods(&config_with(&["ivw_fe"])).expect("ivw_fe is registered");
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].descriptor.method_id, "ivw_fe");
        assert_eq!(resolved[0].descriptor.kind, MethodKind::Univariable);
    }

    /// An empty method list would produce a run that read every source and fitted
    /// nothing, which succeeds and writes an empty output.
    #[test]
    fn a_run_with_no_methods_is_rejected() {
        let err = resolve_methods(&config_with(&[])).expect_err("must reject");
        assert!(err.to_string().contains("no methods"), "{err}");
    }

    /// An unknown method must list what is available, before anything is read.
    #[test]
    fn an_unknown_method_is_rejected_with_the_known_ones() {
        let err = resolve_methods(&config_with(&["ivw2"])).expect_err("must reject");
        assert!(matches!(err, CausalError::UnknownMethod { .. }));
        assert!(err.to_string().contains("ivw_fe"), "{err}");
    }

    /// A network method must be refused before anything is read, and the refusal must
    /// name where the seam is driven — a reader who only learns "cannot" goes looking
    /// for a bug in the runner.
    #[test]
    fn a_non_univariable_method_is_refused_and_names_its_stage() {
        // Built here rather than through the registry: no non-univariable method is
        // registered yet, and the property under test is the message, not the lookup.
        let err = exposure::unsupported_kind("mr2g", MethodKind::Network);
        assert!(
            matches!(
                err,
                CausalError::UnsupportedMethodKind {
                    stage: "run_causal_network",
                    ..
                }
            ),
            "{err:?}"
        );
        let rendered = err.to_string();
        assert!(rendered.contains("run_causal_network"), "{rendered}");
        assert!(rendered.contains("second stage"), "{rendered}");

        let multi_env = exposure::unsupported_kind("mr_eills", MethodKind::MultiEnvironment);
        assert!(
            multi_env.to_string().contains("run_multi_environment_mr"),
            "{multi_env}"
        );
    }

    /// The pair accounting identity, as an executable statement. A 3-trait full grid is
    /// 9 ordered pairs: 3 on the diagonal, and 6 that must each be fitted, declined, or
    /// failed.
    #[test]
    fn a_full_grid_of_pairs_is_accounted_for() {
        let summary = summary_over(
            9,
            CausalCounts {
                estimates: 4,
                failed_fits: 1,
                declined: 1,
                self_pairs_skipped: 3,
                ..CausalCounts::default()
            },
        );
        assert!(summary.pairs_accounted_for(1));

        // Lose one pair and the identity must notice.
        let mut lost = summary.clone();
        lost.counts.declined = 0;
        assert!(
            !lost.pairs_accounted_for(1),
            "an unexplained pair must fail the identity"
        );
    }

    /// A whole exposure that failed accounts for its own pairs at once, which is what
    /// stops a legitimately failed exposure from reading as lost pairs.
    #[test]
    fn a_failed_exposure_accounts_for_its_own_pairs() {
        // Exposure `a` failed outright; `b` and `c` each fitted their two pairs.
        let summary = summary_over(
            9,
            CausalCounts {
                estimates: 4,
                self_pairs_skipped: 2,
                failed_exposures: 1,
                pairs_abandoned: 3,
                ..CausalCounts::default()
            },
        );
        assert!(summary.pairs_accounted_for(1));
    }

    /// The reason abandonment is a pair count and not a multiplication: under an
    /// explicit-pair policy the exposures have different widths, so no single width
    /// reconciles the grid. Here `a` was planned 5 pairs and `b` 1, and `a` failed.
    #[test]
    fn a_ragged_plans_failed_exposure_accounts_for_its_own_width() {
        let summary = summary_over(
            6,
            CausalCounts {
                estimates: 1,
                failed_exposures: 1,
                pairs_abandoned: 5,
                ..CausalCounts::default()
            },
        );
        assert!(summary.pairs_accounted_for(1));

        // The old rule — failed exposures times a width — would have needed a width of
        // 5 here and 1 for the other exposure. Under-report the abandonment and the
        // identity must fail rather than quietly pass.
        let mut under = summary.clone();
        under.counts.pairs_abandoned = 1;
        assert!(!under.pairs_accounted_for(1));
    }

    /// Per-(pair, method) counts divide back to pairs, so adding a second method must
    /// not make the identity look like twice the work.
    #[test]
    fn two_methods_do_not_double_the_pair_count() {
        let summary = summary_over(
            4,
            CausalCounts {
                estimates: 4,
                self_pairs_skipped: 2,
                ..CausalCounts::default()
            },
        );
        assert!(summary.pairs_accounted_for(2));
    }

    #[test]
    fn kind_counts_merge_the_three_disposition_maps() {
        let mut summary = PairwiseMrErrorSummary::default();
        summary
            .totals
            .failures_per_kind
            .insert("insufficient_instruments".to_string(), 3);
        summary
            .totals
            .diagnostics_per_kind
            .insert("screened_before_fitting".to_string(), 2);
        summary
            .totals
            .exceptions_per_kind
            .insert("weak_instruments".to_string(), 7);

        let counts = kind_counts(&summary);
        assert_eq!(counts.get("insufficient_instruments"), Some(&3));
        assert_eq!(counts.get("screened_before_fitting"), Some(&2));
        assert_eq!(counts.get("weak_instruments"), Some(&7));
    }

    #[test]
    fn append_skip_existing_is_refused_before_session_or_input_loading() {
        let temp = tempfile::tempdir().expect("temp dir");
        let output = temp.path().join("out");
        let run = CausalRunConfig {
            output_path: output.to_string_lossy().into_owned(),
            annotations: empiroar_runtime::run_metadata::RunAnnotations {
                run_id: Some(empiroar_runtime::run_metadata::RunId::parse("mr-skip-1").unwrap()),
                ..Default::default()
            },
            write_mode: empiroar_storage::WriteMode::AppendSkipExisting,
            ..CausalRunConfig::default()
        };
        let loaded = std::cell::Cell::new(false);
        let err = run_pairwise_mr_with_paths(
            &run,
            &PairwiseMrConfig::default(),
            &parameter_report::MrInputPaths::default(),
            || -> Result<PairwiseMrInputs<'_>, CausalError> {
                loaded.set(true);
                Err(CausalError::Output("input loader must not run".to_string()))
            },
        )
        .expect_err("unsupported mode must fail before input loading");

        assert_eq!(
            err.to_string(),
            "experimental mr: --write-mode append-skip-existing is not supported for the \
             pairwise MR tables; supported: error-if-exists, overwrite",
            "input failure must not mask the unsupported mode"
        );
        assert!(!loaded.get(), "unsupported mode must not invoke the loader");
        assert!(
            !output.exists(),
            "refusal must not create logs, metadata, result tables, or staging"
        );
    }

    #[test]
    fn empty_trait_panel_writes_failed_sidecar_for_the_assigned_run_id() {
        let temp = tempfile::tempdir().expect("temp dir");
        let output = temp.path().to_string_lossy().to_string();
        let run = CausalRunConfig {
            output_path: output.clone(),
            annotations: empiroar_runtime::run_metadata::RunAnnotations {
                run_id: Some(empiroar_runtime::run_metadata::RunId::parse("failed-mr-1").unwrap()),
                description: Some("empty panel".to_string()),
                tags: vec!["failed".to_string()],
            },
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            ..CausalRunConfig::default()
        };
        let config = PairwiseMrConfig::default();
        let sources: &[std::sync::Arc<dyn empiroar_sumstats::SumstatSource>] = &[];
        let ld = crate::IdentityLdSource;
        let harmonizer = crate::AlleleHarmonizer::default();
        let selectors = crate::SelectorChain::keep_all();
        let inputs = PairwiseMrInputs {
            sources,
            ld: &ld,
            harmonizer: &harmonizer,
            selectors: &selectors,
            pair_selector: None,
            trait_correlation: None,
            instrument_allowlist: None,
        };

        let err = run_pairwise_mr(&run, &config, || Ok::<_, CausalError>(inputs))
            .expect_err("empty panel must fail");
        assert!(
            err.to_string().contains("no summary-statistic sources"),
            "metadata-write failure must not mask the original error, got {err}"
        );

        let sidecar = temp
            .path()
            .join("metadata")
            .join("causal_pairwise_mr__failed-mr-1.jsonl");
        assert!(
            sidecar.exists(),
            "expected failed sidecar at {}",
            sidecar.display()
        );
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sidecar).expect("read sidecar"))
                .expect("sidecar json");
        assert_eq!(json["status"], "failed");
        assert_eq!(json["run_id"], "failed-mr-1");
        assert_eq!(json["description"], "empty panel");
        assert_eq!(json["tags"], serde_json::json!(["failed"]));
        assert_eq!(json["analysis_type"], "causal_pairwise_mr");
        assert!(json["created_at"].as_str().is_some_and(|s| !s.is_empty()));
        assert_eq!(json["analysis_specific"]["inputs"]["n_traits"], 0);
        assert_eq!(json["analysis_specific"]["outputs"]["estimate_rows"], 0);
    }
}
