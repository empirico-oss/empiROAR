//! CLI arg mapping + execution for `empiroar experimental mr`.
//!
//! # What this module has to construct that a config cannot carry
//!
//! `run_pairwise_mr` takes its collaborators as trait objects
//! ([`PairwiseMrInputs`]), not as paths, because the engine is deliberately
//! agnostic about where summary statistics and matrices come from. So this is where
//! the CLI's paths become the concrete implementors: a
//! [`GwasParquetSumstatSource`] panel, an [`AlleleHarmonizer`], an
//! [`IdentityLdSource`], and optionally a [`ParquetTraitCorrelationSource`].
//!
//! Two of those choices are worth stating because they are currently the *only*
//! option rather than a preference:
//!
//! - [`IdentityLdSource`] asserts instruments are independent rather than measuring
//!   it. That is configured-correct here and not a stub — no shipped method sets
//!   `requires_ld`, so the runner builds no matrix at all — but it stops being
//!   correct the moment a correlated-instrument method exists.
//! - [`SelectorChain::keep_all`] keeps every candidate the discovery scan returned,
//!   so `--instrument-p-threshold` is the entire instrument-selection story. There
//!   is no clumping and no Steiger filter yet.

use std::error::Error;
use std::sync::Arc;

// Through the experimental boundary rather than a direct dependency: `empiroar`
// deliberately has no edge to a prototype crate, so the one door is
// `empiroar_experimental`. The path also keeps the status visible at every use site.
// Through the crate root, not module paths: the crate-API minimization made `harmonize`
// and `registry` private and re-exported their types here, so the root is the
// supported surface. Reaching for a module path would break on the next narrowing.
use empiroar_experimental::causal_inference::runner::DEFAULT_INSTRUMENT_P_THRESHOLD;
use empiroar_experimental::causal_inference::{
    run_pairwise_mr_with_paths, AlleleHarmonizer, CausalRunConfig, IdentityLdSource,
    InstrumentAllowlist, MrInputPaths, MrMethodParams, PairPlan, PairPolicy, PairwiseMrConfig,
    PairwiseMrInputSource, PairwiseMrInputs, PairwiseMrSummary, ParquetTraitCorrelationSource,
    SelectorChain, TraitCorrelation, TraitCorrelationSource,
};
use empiroar_identity::phenotype_io::read_phenotype_ids_from_file;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::create_storage_backend;
use empiroar_sumstats::{GwasParquetSumstatSource, SumstatSource};

use crate::cli::args::MrArgs;

/// Parse a comma-separated list into a trimmed, non-empty selection.
///
/// The same shape as `pheno_assoc`'s parser, which is deliberately not shared: that
/// one is `pub(crate)` to its own module and both are four lines, so the coupling
/// would cost more than the duplication saves.
fn parse_csv(raw: &Option<String>) -> Option<Vec<String>> {
    raw.as_ref().map(|s| {
        s.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// Resolve a selection from an inline CSV or a list file, inline taking precedence.
fn resolve_selection(
    inline: &Option<String>,
    list_file: &Option<String>,
    what: &str,
) -> Result<Option<Vec<String>>, Box<dyn Error>> {
    if let Some(selection) = parse_csv(inline) {
        if !selection.is_empty() {
            return Ok(Some(selection));
        }
    }
    if let Some(path) = list_file {
        let ids = read_phenotype_ids_from_file(path)
            .map_err(|e| format!("failed to read --{what} file '{path}': {e}"))?;
        if !ids.is_empty() {
            return Ok(Some(ids));
        }
    }
    Ok(None)
}

/// Read `exposure_id,outcome_id` pairs, one per line, skipping blanks.
fn read_pair_list(path: &str) -> Result<Vec<(String, String)>, Box<dyn Error>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read --pair-list file '{path}': {e}"))?;
    let mut pairs = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (exposure, outcome) = line.split_once(',').ok_or_else(|| {
            format!(
                "--pair-list '{path}' line {}: expected 'exposure_id,outcome_id', got '{line}'",
                index + 1
            )
        })?;
        let (exposure, outcome) = (exposure.trim(), outcome.trim());
        if exposure.is_empty() || outcome.is_empty() {
            return Err(format!(
                "--pair-list '{path}' line {}: both ids must be non-empty, got '{line}'",
                index + 1
            )
            .into());
        }
        pairs.push((exposure.to_string(), outcome.to_string()));
    }
    if pairs.is_empty() {
        return Err(format!("--pair-list '{path}' contained no pairs").into());
    }
    Ok(pairs)
}

/// Resolve which pairs to fit.
///
/// The three policies are mutually exclusive, and asking for two is refused rather
/// than silently resolved by precedence: a run that quietly ignored `--pair-list`
/// because `--exposures` was also given would fit a different set than the operator
/// asked for and report success.
fn pair_policy_from_args(a: &MrArgs) -> Result<PairPolicy, Box<dyn Error>> {
    let cross = parse_csv(&a.exposures).is_some() || parse_csv(&a.outcomes).is_some();
    let explicit = a.pair_list.is_some();
    if cross && explicit {
        return Err(
            "--pair-list cannot be combined with --exposures/--outcomes: they are two \
             different ways to choose the same thing"
                .into(),
        );
    }
    if explicit {
        let pairs = read_pair_list(a.pair_list.as_deref().expect("checked above"))?;
        return Ok(PairPolicy::ExplicitPairs { pairs });
    }
    match (parse_csv(&a.exposures), parse_csv(&a.outcomes)) {
        (None, None) => Ok(PairPolicy::FullGrid),
        (Some(exposures), Some(outcomes)) => Ok(PairPolicy::ExposuresVsOutcomes {
            exposures,
            outcomes,
        }),
        // One without the other is a half-written intent. Defaulting the missing
        // side to "everything" would turn a typo into a K-times-larger run.
        (Some(_), None) => Err("--exposures requires --outcomes".into()),
        (None, Some(_)) => Err("--outcomes requires --exposures".into()),
    }
}

/// Build the run-level and stage-level configs from parsed args. An invalid
/// `--run-id` fails here; an absent one is generated by the engine. The run
/// config carries no storage policy: remote roots (the output tables, the
/// write-mode preflight, and the metadata sidecar writer) consume the policy
/// the entry funnel accepted.
pub(crate) fn mr_configs_from_args(
    a: &MrArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(CausalRunConfig, PairwiseMrConfig), Box<dyn Error>> {
    let methods = parse_csv(&Some(a.methods.clone())).unwrap_or_default();
    if methods.is_empty() {
        return Err("--methods resolved to no methods".into());
    }
    if a.instrument_allowlist.is_some() && a.instrument_p_threshold.is_none() {
        // Refused rather than defaulted, because the default is the one value that
        // silently undoes the flag: an allowlist clumped at a looser p1 than 5e-8 has
        // most of its variants dropped by the discovery scan before the allowlist is
        // consulted, and the run reports a smaller instrument set with no indication
        // that a default did it. Stating the threshold is how the operator confirms the
        // two were chosen together.
        return Err(
            "--instrument-allowlist needs an explicit --instrument-p-threshold: the 5e-8 \
             default would drop allowlisted variants selected under a looser threshold. \
             Pass the p1 the allowlist was built at (or 1.0 to defer entirely to the list)"
                .into(),
        );
    }
    if a.trait_correlation_floor.is_some() && a.trait_correlation.is_none() {
        // Distinguishable states the engine already reports separately, but the
        // operator mistake is unambiguous here: a floor with no matrix screens
        // nothing, which looks identical to a run with no floor.
        return Err(
            "--trait-correlation-floor needs --trait-correlation: without a matrix the \
             screen has no statistic and would decline nothing"
                .into(),
        );
    }

    let mut method_params = MrMethodParams::default();
    if let Some(floor) = a.output_min_p {
        method_params.p_value_floor = floor;
    }
    if let Some(threshold) = a.weak_instrument_f_threshold {
        method_params.weak_instrument_f_threshold = threshold;
    }

    let run = CausalRunConfig {
        output_path: a.output.clone(),
        staging_dir: a.staging_dir.clone(),
        annotations: RunAnnotations::try_from(&a.annotations)?,
        write_mode: a.write_mode,
        // The resolved budget itself. A zero sentinel would defer to `num_cpus`
        // inside the engine and could silently disagree with the budget that sized the pool.
        num_threads: crate::cli::common::effective_thread_count(threads),
        resource_profile_enabled: a.resource_profile,
        resource_profile_interval_seconds: a.resource_profile_interval,
        resource_profile_output_timeseries: a.resource_profile_output_timeseries.clone(),
        explicit: a.occurrences.clone(),
        parameter_source: if a.from_python {
            empiroar_runtime::parameter_report::ParameterSource::Python
        } else {
            empiroar_runtime::parameter_report::ParameterSource::Cli
        },
        threads_explicit: a.threads_explicit,
        sample_set_id: a.sample_set_id.clone(),
    };

    let config = PairwiseMrConfig {
        methods,
        method_params,
        pairs: pair_policy_from_args(a)?,
        // The engine's own constant, not a copy: `args.rs` cannot carry it as a clap
        // default and still tell an explicit 5e-8 from an unconsidered one.
        instrument_p_threshold: a
            .instrument_p_threshold
            .unwrap_or(DEFAULT_INSTRUMENT_P_THRESHOLD),
        chromosomes: parse_csv(&a.chromosomes),
        trait_correlation_floor: a.trait_correlation_floor,
        decline_recording: a.decline_recording,
    };

    Ok((run, config))
}

pub(crate) fn mr_input_paths(args: &MrArgs) -> MrInputPaths {
    MrInputPaths {
        gwas_results: args.gwas_results.clone(),
        trait_correlation: args.trait_correlation.clone(),
        instrument_allowlist: args.instrument_allowlist.clone(),
    }
}

/// Discover the trait panel from the GWAS tree.
///
/// One listing for the whole panel — see
/// [`GwasParquetSumstatSource::discover_panel`] for why a loop over `discover`
/// would be one full listing of the tree per trait.
///
/// A remote `gwas_results` root consumes the storage policy the entry
/// funnel accepted; a local root never consults the storage owner.
fn discover_panel(a: &MrArgs) -> Result<Vec<Arc<dyn SumstatSource>>, Box<dyn Error>> {
    let selection = resolve_selection(&a.traits, &a.trait_list, "trait-list")?;
    let storage = create_storage_backend(&a.gwas_results)
        .map_err(|e| format!("failed to open '{}': {e}", a.gwas_results))?;

    let panel = GwasParquetSumstatSource::discover_panel(
        &a.gwas_results,
        storage.as_ref(),
        &a.sample_set_id,
        selection.as_deref(),
    )?;

    log::info!(
        "discovered {} trait(s) under sample set '{}' at {}",
        panel.len(),
        a.sample_set_id,
        a.gwas_results
    );
    Ok(panel
        .into_iter()
        .map(|source| Arc::new(source) as Arc<dyn SumstatSource>)
        .collect())
}

/// Read `P` over the panel's traits, in the panel's order.
///
/// The order matters: row `i` has to be the trait the run calls index `i`, and the
/// panel is what fixes that.
fn read_trait_correlation(
    path: &str,
    sources: &[Arc<dyn SumstatSource>],
) -> Result<TraitCorrelation, Box<dyn Error>> {
    let source = ParquetTraitCorrelationSource::read(path)?;
    let trait_ids: Vec<Arc<str>> = sources
        .iter()
        .map(|source| Arc::from(source.trait_id()))
        .collect();
    if source.n_traits_in_file() < trait_ids.len() {
        // Not an error — an absent pair reads as uncorrelated by design — but a
        // screened run that quietly declines most of its grid because `P` was short
        // is worth saying out loud.
        log::warn!(
            "trait correlations at '{path}' mention {} trait(s) but the panel has {}; \
             pairs absent from the matrix read as uncorrelated and a screen will decline them",
            source.n_traits_in_file(),
            trait_ids.len()
        );
    }
    Ok(source.correlation(&trait_ids)?)
}

/// What the CLI reads from disk for one run, owned so the run can borrow it.
struct LoadedMrInputs {
    sources: Vec<Arc<dyn SumstatSource>>,
    trait_correlation: Option<TraitCorrelation>,
    instrument_allowlist: Option<InstrumentAllowlist>,
    harmonizer: AlleleHarmonizer,
    selectors: SelectorChain,
}

impl LoadedMrInputs {
    fn load(args: &MrArgs, config: &PairwiseMrConfig) -> Result<Self, Box<dyn Error>> {
        let sources = discover_panel(args)?;
        let trait_correlation = match &args.trait_correlation {
            Some(path) => Some(read_trait_correlation(path, &sources)?),
            None => None,
        };
        let instrument_allowlist = match &args.instrument_allowlist {
            Some(path) => Some(read_instrument_allowlist(path, config, &sources)?),
            None => None,
        };
        Ok(Self {
            sources,
            trait_correlation,
            instrument_allowlist,
            harmonizer: AlleleHarmonizer::default(),
            selectors: SelectorChain::keep_all(),
        })
    }
}

impl PairwiseMrInputSource for LoadedMrInputs {
    fn inputs(&self) -> PairwiseMrInputs<'_> {
        PairwiseMrInputs {
            sources: &self.sources,
            ld: &IdentityLdSource,
            harmonizer: &self.harmonizer,
            selectors: &self.selectors,
            pair_selector: None,
            trait_correlation: self.trait_correlation.as_ref(),
            instrument_allowlist: self.instrument_allowlist.as_ref(),
        }
    }
}

#[cfg(test)]
mod parameter_report_alignment {
    use clap::{CommandFactory, Parser};

    use super::mr_configs_from_args;
    use crate::cli::args::MrArgs;
    use crate::cli::commands::report_alignment::assert_alignment;

    #[derive(Parser)]
    struct MrTestCli {
        #[command(flatten)]
        m: MrArgs,
    }

    #[test]
    fn mr_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
        let argv = ["mr", "--gwas-results", "gwas", "--output", "out"];
        let parsed = MrTestCli::try_parse_from(argv).expect("parse");
        let (run, config) = mr_configs_from_args(
            &parsed.m,
            &empiroar_settings::Sourced::new(1, empiroar_settings::Source::Explicit),
        )
        .expect("config");
        let report = empiroar_experimental::causal_inference::parameter_report(
            &run,
            &config,
            &empiroar_experimental::causal_inference::MrInputPaths {
                gwas_results: parsed.m.gwas_results.clone(),
                trait_correlation: None,
                instrument_allowlist: None,
            },
        )
        .expect("report");
        let renamed = [
            ("output", "output_path"),
            ("gwas_results", "gwas_results_path"),
            ("trait_correlation", "trait_correlation_path"),
            ("instrument_allowlist", "instrument_allowlist_path"),
            ("trait_list", "traits"),
            ("exposures", "pair_policy"),
            ("outcomes", "pair_policy"),
            ("pair_list", "pair_policy"),
            ("threads", "num_threads"),
        ];
        assert_alignment(
            &MrTestCli::command(),
            &report,
            &renamed,
            empiroar_experimental::causal_inference::MR_REPORT_ALLOWLIST,
            empiroar_experimental::causal_inference::MR_DOCUMENTED_NON_CLAP,
            "MrArgs",
        );
    }
}

/// Build the configs and run the stage. Inputs are loaded inside the run session,
/// so a missing `--gwas-results` tree is recorded as `status=failed`.
pub(crate) fn execute_experimental_mr(
    args: &MrArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<PairwiseMrSummary, Box<dyn Error>> {
    let (run, config) = mr_configs_from_args(args, threads)?;
    let paths = mr_input_paths(args);
    run_pairwise_mr_with_paths(&run, &config, &paths, || {
        LoadedMrInputs::load(args, &config)
    })
}

/// Read the allowlist and refuse a panel it does not cover.
///
/// Coverage is checked here rather than in the engine because this is where the panel
/// and the file are both in hand, and before the first read is the only place the check
/// is free. A partially covered panel is refused rather than given a reading — see
/// [`InstrumentAllowlist`]'s docs for why neither reading is safe.
fn read_instrument_allowlist(
    path: &str,
    config: &PairwiseMrConfig,
    sources: &[Arc<dyn SumstatSource>],
) -> Result<InstrumentAllowlist, Box<dyn Error>> {
    let allowlist = InstrumentAllowlist::read(path)?;
    // Through `PairPlan` rather than by matching on the policy here: which traits a
    // policy puts on the exposure axis is defined there, and a second copy of
    // it would silently miss a policy added later. The run resolves the plan again —
    // one O(K) resolution against a run that reads the whole tree.
    let trait_ids: Vec<Arc<str>> = sources
        .iter()
        .map(|source| Arc::from(source.trait_id()))
        .collect();
    let plan = PairPlan::resolve(&config.pairs, &trait_ids)?;
    allowlist.require_covers(&plan.exposure_ids(&trait_ids))?;
    Ok(allowlist)
}
