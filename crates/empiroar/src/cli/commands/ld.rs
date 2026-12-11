//! `ld`, `ld-prune` CLI wiring (config builders and execute functions).

use std::collections::HashMap;
use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use log::{info, warn};

use empiroar_identity::sample_set_config::{
    create_sample_sets_from_configs, read_sample_ids_from_file, resolve_sample_set_configs,
    SampleSetVariantQcConfig,
};
use empiroar_storage::backend::{create_storage_backend, read_text_file};
use empiroar_variant_ops::VariantQcCliPolicy;

use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_ld::ld_prune::{
    self, DenseFastPath, LdPruneConfig, LdPruneSampleSet, PackMode, PruneMode, R2BoundSkip,
    SampleSetSummary,
};
use empiroar_ld::parameter_report::{LdProvenance, LdPruneResolved, LdReportResolved};
use empiroar_ld::parquet_ld::{
    self, IndexPairing, IndexTargets, LDConfig, LdMetrics, LdReportSummary,
};
use empiroar_ld::run_metadata::{
    ld_report_output_root, LdPruneAnalysisMetadata, LdPruneInputs, LdPruneParameters,
    LdReportAnalysisMetadata, LdReportInputs, LdReportParameters, LdSampleSubsetProvenance,
    LdVariantQcParameters, LD_PRUNE_RUN, LD_RUN,
};
use empiroar_runtime::parameter_report::{ParameterReport, ParameterSource};
use empiroar_runtime::resource_profile::{
    write_resource_profile_timeseries, ResourceProfileConfig, ResourceProfileSession,
};
use empiroar_runtime::run_metadata::{RunAnnotations, RunReport, RunSession};
use empiroar_storage::{UnsupportedWriteMode, WriteMode, WriteModeSupport};

use crate::cli::args::{LdArgs, LdPruneArgs};
use crate::cli::common::{parse_chromosomes_from_opt, resolve_requested_chromosomes};

// --- ld-prune wiring ---

/// Resolved config for `empiroar ld-prune`. Holds the same fields the
/// [`ld_prune::LdPruneConfig`] needs, but stages a few items
/// (variant-allowlist file path, sample-set CLI surface, all-samples
/// shorthand) that are resolved against the input Roar inside
/// [`execute_ld_prune`].
#[derive(Debug, Clone)]
pub(crate) struct LdPruneCliConfig {
    pub genetic_data_path: String,
    pub output_dir: PathBuf,
    pub r2_threshold: f64,
    pub window_kb: u32,
    pub window_variants: usize,
    pub prune_mode: PruneMode,
    pub prune_batch_size: usize,
    pub prune_prefetch_depth: usize,
    pub prune_decode_width: usize,
    pub prune_tile_blocks: usize,
    pub prune_tile_halo_blocks: usize,
    pub prune_wave_blocks: usize,
    pub debug_decisions_path: Option<PathBuf>,
    pub dense_fast_path: DenseFastPath,
    pub pack_mode: PackMode,
    pub r2_bound_skip: R2BoundSkip,
    pub num_threads: usize,
    pub variant_qc_global: SampleSetVariantQcConfig,
    pub sample_set_config_file: Option<String>,
    pub cli_sample_sets: Vec<String>,
    pub include_samples_file: Option<String>,
    pub target_chromosomes: Vec<String>,
    pub write_mode: WriteMode,
    pub variant_list_file: Option<String>,
    pub annotations: RunAnnotations,
    pub resource_profile_enabled: bool,
    pub resource_profile_interval_seconds: f64,
    pub resource_profile_output_timeseries: Option<String>,
    pub provenance: LdProvenance,
}

pub(crate) fn ld_prune_config_from_args(
    a: LdPruneArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<LdPruneCliConfig, Box<dyn Error>> {
    let num_threads = crate::cli::common::effective_thread_count(threads);

    crate::cli::validate::validate_include_samples_exclusive(
        a.include_samples.is_some(),
        a.sample_set_config.is_some(),
        !a.sample_set.is_empty(),
    )?;
    crate::cli::validate::validate_closed_unit(a.r2, "r2")?;
    crate::cli::validate::validate_window(a.window_kb, a.window_variants)?;

    let bounds = a.variant_qc.thresholds();
    let variant_qc_global = SampleSetVariantQcConfig {
        min_mac: bounds.min_mac,
        max_mac: bounds.max_mac,
        min_maf: bounds.min_maf,
        max_maf: bounds.max_maf,
        max_missingness: bounds.max_missingness,
        variant_list_filter: None,
    };
    variant_qc_global.validate("<global>")?;

    let target_chromosomes = parse_chromosomes_from_opt(a.target_chromosomes.clone())?;
    let annotations = RunAnnotations::try_from(&a.annotations)?;

    Ok(LdPruneCliConfig {
        genetic_data_path: a.genetic_data,
        output_dir: PathBuf::from(a.output),
        r2_threshold: a.r2,
        window_kb: a.window_kb,
        window_variants: a.window_variants,
        prune_mode: a.prune_mode,
        prune_batch_size: a.prune_batch_size,
        prune_prefetch_depth: a.prune_prefetch_depth,
        prune_decode_width: a.prune_decode_width,
        prune_tile_blocks: a.prune_tile_blocks,
        prune_tile_halo_blocks: a.prune_tile_halo_blocks,
        prune_wave_blocks: a.prune_wave_blocks,
        debug_decisions_path: a.debug_decisions.map(PathBuf::from),
        dense_fast_path: a.dense_fast_path,
        pack_mode: a.ld_pack_mode,
        r2_bound_skip: a.r2_bound_skip,
        num_threads,
        variant_qc_global,
        sample_set_config_file: a.sample_set_config,
        cli_sample_sets: a.sample_set,
        include_samples_file: a.include_samples,
        target_chromosomes,
        write_mode: a.write_mode,
        variant_list_file: a.variant_list,
        annotations,
        resource_profile_enabled: a.resource_profile,
        resource_profile_interval_seconds: crate::cli::common::clamped_resource_profile_interval(
            a.resource_profile_interval,
        ),
        resource_profile_output_timeseries: a.resource_profile_output_timeseries,
        provenance: ld_provenance(
            &a.occurrences,
            a.from_python,
            a.threads_explicit,
            num_threads,
        ),
    })
}

fn ld_provenance(
    occurrences: &std::collections::BTreeSet<String>,
    from_python: bool,
    threads_explicit: bool,
    num_threads: usize,
) -> LdProvenance {
    let source = if from_python {
        ParameterSource::Python
    } else {
        ParameterSource::Cli
    };
    LdProvenance::from_boundary(occurrences.clone(), source, threads_explicit, num_threads)
}

fn open_session(
    kind: empiroar_runtime::run_metadata::RunKind,
    annotations: empiroar_runtime::run_metadata::RunAnnotations,
    output_root: impl Into<String>,
    write_mode: WriteMode,
    tool: &str,
    report: ParameterReport,
) -> Result<empiroar_runtime::run_metadata::RunSession, Box<dyn Error>> {
    let output_root = output_root.into();
    match RunSession::open(kind, annotations, output_root, write_mode) {
        Ok(session) => {
            let session = session.with_parameter_report(report.clone());
            report.log(tool, Some(session.run_id().as_str()));
            Ok(session)
        }
        Err(error) => {
            report.log(tool, None);
            Err(error.into())
        }
    }
}

/// Read one variant ID per line; ignore blanks and `#`/`//` comments. `flag`
/// is the originating CLI flag name, used only for error messages.
fn read_variant_list_file(path: &str, flag: &str) -> Result<Vec<String>, Box<dyn Error>> {
    let content = read_text_file(path)
        .map_err(|e| format!("Failed to read {} file '{}': {}", flag, path, e))?;
    let mut ids = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        ids.push(line.to_string());
    }
    if ids.is_empty() {
        return Err(format!("{} file '{}' contained no variant IDs", flag, path).into());
    }
    Ok(ids)
}

/// Parse an inclusive `START-END` base-pair region for `--index-region`.
fn parse_index_region(s: &str) -> Result<(u32, u32), Box<dyn Error>> {
    let (start_str, end_str) = s
        .split_once('-')
        .ok_or_else(|| format!("--index-region must be START-END, got '{s}'"))?;
    let start: u32 = start_str
        .trim()
        .parse()
        .map_err(|_| format!("--index-region start is not a valid position: '{start_str}'"))?;
    let end: u32 = end_str
        .trim()
        .parse()
        .map_err(|_| format!("--index-region end is not a valid position: '{end_str}'"))?;
    if end < start {
        return Err(format!("--index-region end ({end}) must be >= start ({start})").into());
    }
    Ok((start, end))
}

/// Merge a repeatable flag's inline values with an optional file of IDs,
/// de-duplicating while preserving first-seen order. Blank inline entries are
/// dropped.
fn merge_variant_ids(
    inline: &[String],
    list_path: Option<&str>,
    list_flag: &str,
) -> Result<Vec<String>, Box<dyn Error>> {
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut ids: Vec<String> = Vec::new();
    for id in inline {
        let id = id.trim();
        if !id.is_empty() && seen.insert(id.to_string()) {
            ids.push(id.to_string());
        }
    }
    if let Some(path) = list_path {
        for id in read_variant_list_file(path, list_flag)? {
            if seen.insert(id.clone()) {
                ids.push(id);
            }
        }
    }
    Ok(ids)
}

/// Resolve the `--index-variant` / `--index-variant-list` / `--index-region`
/// and `--variant-set` / `--variant-set-list` flags into an optional
/// [`IndexTargets`]. Returns `None` (classic all-by-all) when neither an index
/// variant nor a variant set is supplied.
///
/// Pairing:
/// - No `--variant-set`: classic [`IndexPairing::Touching`] window scan over
///   the index variants (unchanged).
/// - `--variant-set` with no index: [`IndexPairing::WithinSet`] all-by-all
///   among the set.
/// - `--variant-set` with `--index-variant`: [`IndexPairing::WithinSet`]
///   index-vs-set (anchors from `--index-variant`, candidates from the set).
///
/// `--index-region` is only meaningful for the window scan; combining it with
/// `--variant-set` is rejected (the set mode bypasses the window/region).
fn resolve_index_targets(a: &LdArgs) -> Result<Option<IndexTargets>, Box<dyn Error>> {
    let variant_ids = merge_variant_ids(
        &a.index_variant,
        a.index_variant_list.as_deref(),
        "--index-variant-list",
    )?;
    let set_ids = merge_variant_ids(
        &a.variant_set,
        a.variant_set_list.as_deref(),
        "--variant-set-list",
    )?;

    let region = match a.index_region.as_deref() {
        Some(s) => Some(parse_index_region(s)?),
        None => None,
    };

    // Variant-set mode: LD strictly within the set (or index-vs-set).
    if !set_ids.is_empty() {
        if region.is_some() {
            return Err(
                "--index-region is not compatible with --variant-set (the set mode bypasses \
                 the sliding window entirely; drop --index-region)"
                    .into(),
            );
        }
        return Ok(Some(IndexTargets {
            variant_ids,
            region: None,
            pairing: IndexPairing::WithinSet,
            set_ids,
        }));
    }

    // `--variant-set-list` given but empty is caught by read_variant_list_file;
    // a bare `--index-variant-list` with only index anchors falls through to the
    // classic window scan below.

    if variant_ids.is_empty() {
        if region.is_some() {
            return Err(
                "--index-region requires at least one --index-variant / --index-variant-list"
                    .into(),
            );
        }
        return Ok(None);
    }

    // A region only makes sense against index variants on a single chromosome.
    // Shared with the pyo3 `LdConfig` constructor so both surfaces agree.
    parquet_ld::validate_index_region(&variant_ids, region)?;

    Ok(Some(IndexTargets {
        variant_ids,
        region,
        pairing: IndexPairing::Touching,
        set_ids: Vec::new(),
    }))
}

pub(crate) fn execute_ld_prune(
    config: LdPruneCliConfig,
) -> Result<Vec<SampleSetSummary>, Box<dyn Error>> {
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        config.write_mode,
        "ld-prune",
        "per-sample-set prune partitions",
    )?
    .mode();
    let sample_subset = config
        .include_samples_file
        .as_deref()
        .map(LdSampleSubsetProvenance::path_only);
    let report = ld_prune_parameter_report(&config)?;
    open_session(
        LD_PRUNE_RUN,
        config.annotations.clone(),
        config.output_dir.to_string_lossy(),
        write_mode,
        "ld-prune",
        report,
    )?
    .run(
        |_| prune_and_report(&config, write_mode),
        || ld_prune_payload(&config, write_mode, sample_subset, Vec::new(), 0),
    )
}

fn prune_resolved(config: &LdPruneCliConfig) -> LdPruneResolved {
    LdPruneResolved {
        genetic_data_path: config.genetic_data_path.clone(),
        output_dir: config.output_dir.to_string_lossy().into_owned(),
        r2_threshold: config.r2_threshold,
        window_kb: config.window_kb,
        window_variants: config.window_variants,
        prune_mode: config.prune_mode,
        prune_batch_size: config.prune_batch_size,
        prune_prefetch_depth: config.prune_prefetch_depth,
        prune_decode_width: config.prune_decode_width,
        prune_tile_blocks: config.prune_tile_blocks,
        prune_tile_halo_blocks: config.prune_tile_halo_blocks,
        prune_wave_blocks: config.prune_wave_blocks,
        debug_decisions: config
            .debug_decisions_path
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned()),
        dense_fast_path: config.dense_fast_path,
        pack_mode: config.pack_mode,
        r2_bound_skip: config.r2_bound_skip,
        write_mode: config.write_mode.to_string(),
        variant_qc: config.variant_qc_global.clone(),
        variant_list: config.variant_list_file.clone(),
        include_samples: config.include_samples_file.clone(),
        sample_set_config: config.sample_set_config_file.clone(),
        sample_set: config.cli_sample_sets.clone(),
        target_chromosomes: config.target_chromosomes.clone(),
        resource_profile: config.resource_profile_enabled,
        resource_profile_interval: config.resource_profile_interval_seconds,
        resource_profile_output_timeseries: config.resource_profile_output_timeseries.clone(),
    }
}

fn prune_and_report(
    config: &LdPruneCliConfig,
    write_mode: WriteMode,
) -> Result<(Vec<SampleSetSummary>, RunReport<LdPruneAnalysisMetadata>), Box<dyn Error>> {
    let resource_profile_config = ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: Duration::from_secs_f64(config.resource_profile_interval_seconds),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    };
    let resource_profile_session = ResourceProfileSession::start(resource_profile_config);

    let (outcome, sample_subset) = match execute_ld_prune_inner(config, write_mode) {
        Ok(v) => v,
        Err(err) => {
            resource_profile_session.abort();
            return Err(err);
        }
    };
    let resource_profile_outcome = resource_profile_session.finish();

    if let (Some(timeseries_path), Some(samples)) = (
        resource_profile_outcome.output_timeseries_path.as_deref(),
        resource_profile_outcome.samples.as_deref(),
    ) {
        let timeseries_result = create_storage_backend(timeseries_path)
            .map_err(|e| e.to_string())
            .and_then(|timeseries_storage| {
                write_resource_profile_timeseries(
                    samples,
                    timeseries_path,
                    timeseries_storage.as_ref(),
                )
                .map_err(|e| e.to_string())
            });
        if let Err(err) = timeseries_result {
            warn!(
                "Resource profile time series write failed; continuing without it: {}",
                err
            );
        }
    }

    info!(
        "ld-prune complete: {} sample set(s) processed, {} partition(s) skipped -> {}",
        outcome.summaries.len(),
        outcome.skipped_partitions,
        config.output_dir.display(),
    );
    let payload = ld_prune_payload(
        config,
        write_mode,
        sample_subset,
        outcome.summaries.clone(),
        outcome.skipped_partitions,
    );
    let report = RunReport::ok(payload).with_resource_profile(resource_profile_outcome.summary);
    Ok((outcome.summaries, report))
}

/// `sample_subset` is the `--include-samples` provenance: with the loaded id
/// count on success, path-only on failure.
fn ld_prune_payload(
    config: &LdPruneCliConfig,
    write_mode: WriteMode,
    sample_subset: Option<LdSampleSubsetProvenance>,
    sample_sets: Vec<SampleSetSummary>,
    skipped_partitions: usize,
) -> LdPruneAnalysisMetadata {
    LdPruneAnalysisMetadata {
        inputs: LdPruneInputs {
            genetic_data_path: config.genetic_data_path.clone(),
            output_dir: config.output_dir.to_string_lossy().into_owned(),
        },
        parameters: LdPruneParameters {
            r2_threshold: config.r2_threshold,
            window_kb: config.window_kb,
            window_variants: config.window_variants,
            prune_mode: config.prune_mode,
            dense_fast_path: config.dense_fast_path,
            pack_mode: config.pack_mode,
            r2_bound_skip: config.r2_bound_skip,
            num_threads: config.num_threads,
            write_mode: write_mode.to_string(),
            variant_qc: ld_prune_variant_qc(config),
            sample_subset,
            sample_set_files: ld_prune_sample_set_files(config),
            target_chromosomes: config.target_chromosomes.clone(),
        },
        sample_sets,
        skipped_partitions,
    }
}

fn ld_prune_variant_qc(config: &LdPruneCliConfig) -> LdVariantQcParameters {
    let mut qc = LdVariantQcParameters::from(&config.variant_qc_global);
    qc.variant_list_path = config.variant_list_file.clone();
    qc
}

fn ld_prune_sample_set_files(config: &LdPruneCliConfig) -> Vec<LdSampleSubsetProvenance> {
    let mut files = Vec::new();
    if let Some(path) = config.sample_set_config_file.clone() {
        files.push(LdSampleSubsetProvenance::path_only(path));
    }
    for spec in &config.cli_sample_sets {
        if let Some((_, path)) = spec.split_once('=') {
            let path = path.trim();
            if !path.is_empty() {
                files.push(LdSampleSubsetProvenance::path_only(path));
            }
        }
    }
    files
}

fn execute_ld_prune_inner(
    config: &LdPruneCliConfig,
    write_mode: WriteMode,
) -> Result<(ld_prune::LdPruneRun, Option<LdSampleSubsetProvenance>), Box<dyn Error>> {
    // A remote roar dataset consumes the policy the entry funnel accepted;
    // a local one is setup-free.
    let repo = ParquetGenotypeRepository::new(&config.genetic_data_path)?;
    let target_chromosomes = resolve_requested_chromosomes(&config.target_chromosomes, &repo)?;
    let repo_total_samples = repo.metadata.total_sample_count as u32;
    let sample_index = std::sync::Arc::clone(repo.sample_index());

    // Validate VariantQcCliPolicy resolution for per-sample-set QC overrides
    // sourced from the JSONL `variant_qc` field. CLI-level per-sample-set
    // overrides are not exposed by `ld-prune` in this iteration; only the
    // global flags + JSONL `variant_qc` are layered.
    let cli_policy = VariantQcCliPolicy {
        global_defaults: config.variant_qc_global.clone(),
        sample_set_overrides: HashMap::new(),
    };

    let variant_list_allowlist = match config.variant_list_file.as_deref() {
        Some(path) => Some(read_variant_list_file(path, "--variant-list")?),
        None => None,
    };

    // Resolve sample sets. Three cases:
    //   1. --include-samples: single implicit set whose subset is that file.
    //   2. --sample-set-config / --sample-set: full multi-ancestry path.
    //   3. nothing: single implicit `all_samples` set (no sample filter).
    let mut ld_prune_sample_sets: Vec<LdPruneSampleSet> = Vec::new();
    let mut sample_subset = None;
    if let Some(include_path) = config.include_samples_file.as_deref() {
        let ids = read_sample_ids_from_file(include_path)?;
        info!(
            "ld-prune: --include-samples '{}' resolved to {} sample IDs",
            include_path,
            ids.len()
        );
        sample_subset = Some(LdSampleSubsetProvenance::loaded(include_path, ids.len()));
        // Verify all IDs exist in the master index; surface a clear error
        // if not (the streaming engine would silently drop them via the
        // `CachedSampleFilter`, masking config bugs).
        let mut missing = 0usize;
        for id in &ids {
            if sample_index.get_index(id).is_none() {
                missing += 1;
            }
        }
        if missing > 0 {
            warn!(
                "ld-prune: {} of {} --include-samples IDs are missing from the Roar sample index",
                missing,
                ids.len()
            );
        }
        ld_prune_sample_sets.push(LdPruneSampleSet {
            sample_set_id: "all_samples".to_string(),
            sample_ids: Some(ids),
            variant_qc: cli_policy.resolve("all_samples", None),
        });
    } else if config.sample_set_config_file.is_some() || !config.cli_sample_sets.is_empty() {
        let merged = resolve_sample_set_configs(
            config.sample_set_config_file.as_deref(),
            &config.cli_sample_sets,
        )?;
        if merged.is_empty() {
            return Err(
                "ld-prune: no sample sets configured. Use --sample-set-config or --sample-set"
                    .into(),
            );
        }
        // Build [`SampleSet`]s just to surface the same intersection /
        // missing-id warnings the GWAS path emits. We do not use the
        // resulting bitmaps directly because the streaming engine relies
        // on `CachedSampleFilter` for bitmap reindexing.
        let _sample_sets = create_sample_sets_from_configs(&merged, &sample_index)?;
        for sc in &merged {
            let ids = match &sc.parsed_sample_ids {
                Some(ids) => ids.clone(),
                None => read_sample_ids_from_file(&sc.sample_set_ids)?,
            };
            let resolved_qc = cli_policy.resolve(&sc.sample_set_id, sc.variant_qc.as_ref());
            ld_prune_sample_sets.push(LdPruneSampleSet {
                sample_set_id: sc.sample_set_id.clone(),
                sample_ids: Some(ids),
                variant_qc: resolved_qc,
            });
        }
    } else {
        info!("ld-prune: no sample-set config — pruning across all samples in the input Roar");
        ld_prune_sample_sets.push(LdPruneSampleSet {
            sample_set_id: "all_samples".to_string(),
            sample_ids: None,
            variant_qc: cli_policy.resolve("all_samples", None),
        });
    }

    let engine_config = LdPruneConfig {
        genetic_data_path: config.genetic_data_path.clone(),
        output_dir: config.output_dir.clone(),
        r2_threshold: config.r2_threshold,
        window_kb: config.window_kb,
        window_variants: config.window_variants,
        prune_mode: config.prune_mode,
        prune_batch_size: config.prune_batch_size,
        prune_prefetch_depth: config.prune_prefetch_depth,
        prune_decode_width: config.prune_decode_width,
        prune_tile_blocks: config.prune_tile_blocks,
        prune_tile_halo_blocks: config.prune_tile_halo_blocks,
        prune_wave_blocks: config.prune_wave_blocks,
        debug_decisions_path: config.debug_decisions_path.clone(),
        target_chromosomes,
        variant_list_allowlist,
        sample_sets: ld_prune_sample_sets,
        dense_fast_path: config.dense_fast_path,
        pack_mode: config.pack_mode,
        r2_bound_skip: config.r2_bound_skip,
        write_mode,
    };

    let outcome = ld_prune::run_ld_prune(&repo, repo_total_samples, &engine_config)?;
    Ok((outcome, sample_subset))
}

// --- ld (window LD report) wiring ---

/// The report `execute_ld_report` logs. Does not log or open a session.
pub(crate) fn ld_parameter_report(
    a: &LdArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<ParameterReport, Box<dyn Error>> {
    let report = LdReportRun::from_args(a, threads)?;
    let sample_subset = a
        .include_samples
        .as_deref()
        .map(LdSampleSubsetProvenance::path_only);
    Ok(report
        .resolved()
        .parameter_report(&report.provenance, sample_subset.as_ref())?)
}

/// The report `execute_ld_prune` logs. Does not log or open a session.
pub(crate) fn ld_prune_parameter_report(
    config: &LdPruneCliConfig,
) -> Result<ParameterReport, Box<dyn Error>> {
    let sample_subset = config
        .include_samples_file
        .as_deref()
        .map(LdSampleSubsetProvenance::path_only);
    Ok(prune_resolved(config).parameter_report(&config.provenance, sample_subset.as_ref())?)
}

pub(crate) fn execute_ld_report(
    a: &LdArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<LdReportSummary, Box<dyn Error>> {
    let report = LdReportRun::from_args(a, threads)?;
    let write_mode = report.admit_write_mode()?;
    let annotations = RunAnnotations::try_from(&a.annotations)?;
    let output_root = ld_report_output_root(&a.output, report.partitioned);
    let sample_subset = a
        .include_samples
        .as_deref()
        .map(LdSampleSubsetProvenance::path_only);
    let parameter_report = report
        .resolved()
        .parameter_report(&report.provenance, sample_subset.as_ref())?;
    open_session(
        LD_RUN,
        annotations,
        output_root,
        write_mode,
        "ld",
        parameter_report,
    )?
    .run(
        |_| report.execute(write_mode),
        || report.payload(write_mode, sample_subset, None),
    )
}

/// `ld` arguments after validation, shared by the engine run and the payload
/// either terminal sidecar records.
struct LdReportRun<'a> {
    args: &'a LdArgs,
    num_threads: usize,
    partitioned: bool,
    window_r2: Option<f64>,
    variant_qc: SampleSetVariantQcConfig,
    target_chromosomes: Vec<String>,
    provenance: LdProvenance,
}

impl<'a> LdReportRun<'a> {
    fn from_args(
        a: &'a LdArgs,
        threads: &empiroar_settings::Sourced<u32>,
    ) -> Result<Self, Box<dyn Error>> {
        let num_threads = crate::cli::common::effective_thread_count(threads);

        if let Some(r2) = a.r2 {
            crate::cli::validate::validate_closed_unit(r2, "r2")?;
        }
        crate::cli::validate::validate_window(a.window_kb, a.window_variants)?;
        // OR-combined D' gates: all require D', the unsigned magnitude is [0, 1],
        // the two signed gates are [-1, 1].
        if let Some(t) = a.window_dprime {
            crate::cli::validate::validate_closed_unit(t, "window_dprime")?;
        }
        if let Some(t) = a.window_dprime_minor {
            crate::cli::validate::validate_signed_unit(t, "window_dprime_minor")?;
        }
        if let Some(t) = a.window_dprime_signed {
            crate::cli::validate::validate_signed_unit(t, "window_dprime_signed")?;
        }
        let has_dprime_gate = a.window_dprime.is_some()
            || a.window_dprime_minor.is_some()
            || a.window_dprime_signed.is_some();
        crate::cli::validate::validate_ld_dprime_metrics(
            has_dprime_gate,
            a.metrics == LdMetrics::R2Dprime,
            "--window-dprime / --window-dprime-minor / --window-dprime-signed",
        )?;

        // Resolve the r² gate explicitly. `--all-by-all` is the sanctioned opt-in
        // for unfiltered output (equivalent to `--r2 0.0`) and is mutually
        // exclusive with any gate flag. Otherwise the r² gate is exactly what the
        // user passed (no silent default): a bare run with no gate errors so a
        // caller cannot accidentally request a genome-scale all-by-all report.
        let has_r2_gate = a.r2.is_some();
        if a.all_by_all && (has_r2_gate || has_dprime_gate) {
            return Err(
                "--all-by-all is mutually exclusive with --r2 / --window-dprime* \
             (it already emits every in-window pair)"
                    .into(),
            );
        }
        let resolved_window_r2 = if a.all_by_all { Some(0.0) } else { a.r2 };
        if resolved_window_r2.is_none() && !has_dprime_gate {
            return Err(
                "no LD emit gate set: pass --r2 or a --window-dprime* gate, \
             or --all-by-all to emit every in-window pair"
                    .into(),
            );
        }

        // Inter-chromosomal mode has no within-chromosome window, so a base-pair
        // region (which is inherently a single-chromosome span) cannot apply.
        if a.inter_chrom && a.index_region.is_some() {
            return Err(
                "--inter-chrom is incompatible with --index-region: a base-pair region is a \
             within-chromosome span and inter-chromosomal LD spans different chromosomes"
                    .into(),
            );
        }
        if a.icld_mem_budget_mib == Some(0) {
            return Err(
                "--icld-mem-budget-mib must be > 0 (omit the flag to auto-size from system RAM)"
                    .into(),
            );
        }
        if a.icld_mem_budget_mib.is_some() && !a.inter_chrom {
            warn!("--icld-mem-budget-mib is ignored unless --inter-chrom is set");
        }

        let bounds = a.variant_qc.thresholds();
        let variant_qc = SampleSetVariantQcConfig {
            min_mac: bounds.min_mac,
            max_mac: bounds.max_mac,
            min_maf: bounds.min_maf,
            max_maf: bounds.max_maf,
            max_missingness: bounds.max_missingness,
            variant_list_filter: None,
        };
        variant_qc.validate("<global>")?;

        let target_chromosomes = parse_chromosomes_from_opt(a.target_chromosomes.clone())?;

        Ok(Self {
            args: a,
            num_threads,
            partitioned: a.partition_shard_rows > 0,
            window_r2: resolved_window_r2,
            variant_qc,
            target_chromosomes,
            provenance: ld_provenance(
                &a.occurrences,
                a.from_python,
                a.threads_explicit,
                num_threads,
            ),
        })
    }

    fn resolved(&self) -> LdReportResolved {
        let args = self.args;
        LdReportResolved {
            genetic_data_path: args.genetic_data.clone(),
            output_path: args.output.clone(),
            partitioned: self.partitioned,
            window_kb: args.window_kb,
            window_variants: args.window_variants,
            window_r2: self.window_r2,
            all_by_all: args.all_by_all,
            window_dprime: args.window_dprime,
            window_dprime_minor: args.window_dprime_minor,
            window_dprime_signed: args.window_dprime_signed,
            metrics: args.metrics,
            dense_fast_path: args.dense_fast_path,
            pack_mode: args.ld_pack_mode,
            r2_bound_skip: args.r2_bound_skip,
            inter_chrom: args.inter_chrom,
            partition_shard_rows: args.partition_shard_rows,
            write_mode: args.write_mode.to_string(),
            variant_qc: self.variant_qc.clone(),
            include_samples: args.include_samples.clone(),
            target_chromosomes: self.target_chromosomes.clone(),
            decode_width: args.decode_width,
            prefetch_depth: args.prefetch_depth,
            wave_blocks: args.wave_blocks,
            index_variant: args.index_variant.clone(),
            index_variant_list: args.index_variant_list.clone(),
            index_region: args.index_region.clone(),
            variant_set: args.variant_set.clone(),
            variant_set_list: args.variant_set_list.clone(),
            extended_metrics: args.extended_metrics,
            icld_mem_budget_mib: args.icld_mem_budget_mib,
            report_progress: args.report_progress,
            progress_interval_secs: args.progress_interval_secs,
        }
    }

    /// A single file has no unit to skip; sharded output skips a finished
    /// `chrom=` shard. Does no I/O.
    fn admit_write_mode(&self) -> Result<WriteMode, UnsupportedWriteMode> {
        let scope = if self.partitioned {
            "sharded output (--partition-shard-rows)"
        } else {
            "single-file output"
        };
        Ok(WriteModeSupport {
            overwrite: true,
            append_skip_existing: self.partitioned,
        }
        .admit((), self.args.write_mode, "ld", scope)?
        .mode())
    }

    fn execute(
        &self,
        write_mode: WriteMode,
    ) -> Result<(LdReportSummary, RunReport<LdReportAnalysisMetadata>), Box<dyn Error>> {
        let a = self.args;
        let num_threads = self.num_threads;
        let partitioned = self.partitioned;
        let resolved_window_r2 = self.window_r2;
        let index_targets = resolve_index_targets(a)?;
        let output_uri = a.output.clone();
        if partitioned {
            // In partitioned mode `--output` names a directory of shards, not a
            // file. A `.parquet` suffix is almost certainly a misconfiguration
            // (single-file habit) that would create a directory literally named
            // `foo.parquet`; warn rather than reject so scripted power-users are not
            // broken.
            if output_uri.to_ascii_lowercase().ends_with(".parquet") {
                warn!(
                    "--partition-shard-rows is set, so --output '{}' is treated as a directory of \
                 chrom=<C>/part-NNNN.parquet shards, not a single file; the '.parquet' suffix \
                 will name the directory itself. Point --output at a directory to avoid confusion.",
                    output_uri
                );
            }
        }
        // The CLI calls `calculate_ld` with an already-open repository, so
        // this is the refuse for this path. Same helper as
        // `calculate_ld_from_parquet`: sharded output is refused when it would
        // delete a genotype `chrom=` directory; single-file output is refused
        // when it would delete a genotype part. A new file inside the dataset
        // is allowed.
        empiroar_ld::ld_output_policy::refuse_ld_output_overlap(
            &a.genetic_data,
            &output_uri,
            partitioned,
        )?;
        let storage = create_storage_backend(&output_uri)
            .map_err(|e| format!("Failed to create storage backend for '{output_uri}': {e}"))?;

        let repo = ParquetGenotypeRepository::new(&a.genetic_data)?;
        let target_chromosomes = resolve_requested_chromosomes(&self.target_chromosomes, &repo)?;
        let repo_total_samples = repo.metadata.total_sample_count as u32;
        let sample_index = std::sync::Arc::clone(repo.sample_index());

        let sample_ids: Option<Vec<String>> = match a.include_samples.as_deref() {
            Some(path) => {
                let ids = read_sample_ids_from_file(path)?;
                let missing = ids
                    .iter()
                    .filter(|id| sample_index.get_index(id).is_none())
                    .count();
                if missing > 0 {
                    warn!(
                        "ld: {} of {} --include-samples IDs are missing from the Roar sample index",
                        missing,
                        ids.len()
                    );
                }
                info!("  - LD sample set: {} samples from {}", ids.len(), path);
                Some(ids)
            }
            None => {
                info!("  - LD sample set: all {repo_total_samples} samples");
                None
            }
        };

        match &index_targets {
            Some(t) if t.pairing == IndexPairing::WithinSet => {
                if t.variant_ids.is_empty() {
                    info!(
                        "  - Variant-set mode: all-by-all among {} set variant(s), window bypassed",
                        t.set_ids.len()
                    );
                } else {
                    info!(
                        "  - Variant-set mode: {} index variant(s) vs {} set variant(s), window bypassed",
                        t.variant_ids.len(),
                        t.set_ids.len()
                    );
                }
            }
            Some(t) => match t.region {
                Some((lo, hi)) => info!(
                    "  - Index-variant mode: {} index variant(s), region {}-{} bp",
                    t.variant_ids.len(),
                    lo,
                    hi
                ),
                None => info!(
                    "  - Index-variant mode: {} index variant(s), symmetric window",
                    t.variant_ids.len()
                ),
            },
            None => info!("  - Index-variant mode: off (all-by-all)"),
        }

        if a.extended_metrics {
            info!("  - Extended metrics: on (r_signed, dprime_signed, phase, aaf1, aaf2)");
        } else if index_targets.is_some() {
            // Index-mode output without extended metrics carries no
            // index_variant/neighbor_variant columns; the index can appear in
            // either variant1 or variant2, so downstream joins must match both.
            info!(
                "  - Note: index mode without --extended-metrics emits no index_variant/neighbor_variant \
             columns; match both variant1 and variant2 to collect an index's pairs"
            );
        }

        let sample_subset = a
            .include_samples
            .as_deref()
            .zip(sample_ids.as_ref())
            .map(|(path, ids)| LdSampleSubsetProvenance::loaded(path, ids.len()));
        let config = LDConfig {
            window_kb: a.window_kb,
            ld_window: a.window_variants,
            window_r2: resolved_window_r2,
            window_dprime: a.window_dprime,
            window_dprime_minor: a.window_dprime_minor,
            window_dprime_signed: a.window_dprime_signed,
            metrics: a.metrics,
            num_threads,
            dense_fast_path: a.dense_fast_path,
            pack_mode: a.ld_pack_mode,
            prefetch_depth: a.prefetch_depth,
            decode_width: a.decode_width,
            wave_blocks: a.wave_blocks,
            variant_qc: self.variant_qc.clone(),
            sample_ids,
            target_chromosomes,
            r2_bound_skip: a.r2_bound_skip,
            index_targets,
            inter_chrom: a.inter_chrom,
            icld_mem_budget_mib: a.icld_mem_budget_mib,
            extended_metrics: a.extended_metrics,
            partition_shard_rows: a.partition_shard_rows,
            write_mode,
            report_progress: a.report_progress,
            progress_interval_secs: a.progress_interval_secs,
            // Derive the storage contract so signed outputs and the
            // window_dprime_signed gate are reported against the original ALT allele
            // even on a minor-allele-encoded dataset.
            genotype_coding:
                empiroar_core::genotype_orientation::DatasetGenotypeCoding::from_dataset_metadata(
                    repo.metadata.minor_allele_encoded,
                    repo.metadata.reference_used,
                ),
        };

        let summary = parquet_ld::calculate_ld(
            &repo,
            repo_total_samples,
            config,
            &output_uri,
            Arc::clone(&storage),
        )?;

        let payload = self.payload(write_mode, sample_subset, Some(summary.clone()));
        Ok((summary, RunReport::ok(payload)))
    }

    fn payload(
        &self,
        write_mode: WriteMode,
        sample_subset: Option<LdSampleSubsetProvenance>,
        summary: Option<LdReportSummary>,
    ) -> LdReportAnalysisMetadata {
        let args = self.args;
        LdReportAnalysisMetadata {
            inputs: LdReportInputs {
                genetic_data_path: args.genetic_data.clone(),
                output_path: args.output.clone(),
                partitioned: self.partitioned,
            },
            parameters: LdReportParameters {
                window_kb: args.window_kb,
                window_variants: args.window_variants,
                window_r2: self.window_r2,
                all_by_all: args.all_by_all,
                window_dprime: args.window_dprime,
                window_dprime_minor: args.window_dprime_minor,
                window_dprime_signed: args.window_dprime_signed,
                metrics: args.metrics,
                dense_fast_path: args.dense_fast_path,
                pack_mode: args.ld_pack_mode,
                r2_bound_skip: args.r2_bound_skip,
                inter_chrom: args.inter_chrom,
                partition_shard_rows: args.partition_shard_rows,
                write_mode: write_mode.to_string(),
                num_threads: self.num_threads,
                variant_qc: LdVariantQcParameters::from(&self.variant_qc),
                sample_subset,
                target_chromosomes: self.target_chromosomes.clone(),
            },
            skipped_partitions: summary
                .as_ref()
                .map(|item| item.skipped_partitions)
                .unwrap_or(0),
            summary,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::args::LdArgs;
    use clap::Parser;
    use empiroar_identity::variant_source::PruneReceipt;
    use empiroar_run_metadata_conformance::Golden;
    use empiroar_settings::{Source, Sourced};

    #[derive(Parser)]
    struct LdTestCli {
        #[command(flatten)]
        args: LdArgs,
    }

    fn ld_args(argv: &[&str]) -> LdArgs {
        LdTestCli::try_parse_from(std::iter::once("ld").chain(argv.iter().copied()))
            .expect("ld clap")
            .args
    }

    /// The CLI calls `calculate_ld` with an already-open repository. A refuse
    /// that lives only on `calculate_ld_from_parquet` leaves this path able
    /// to delete `chrom=<C>/` before decode.
    #[test]
    fn execute_refuses_a_sharded_output_that_is_the_genotype_root() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let chrom = root.join("chrom=chr1");
        std::fs::create_dir(&chrom).unwrap();
        std::fs::write(chrom.join("part-0000.parquet"), b"genotype-shard").unwrap();
        std::fs::write(
            root.join("metadata.json"),
            br#"{
                "total_sample_count": 1,
                "total_entity_count": 1,
                "sample_ids": ["s1"],
                "description": "cli overlap fixture",
                "file_mappings": [{
                    "chrom": "chr1",
                    "file_path": "chrom=chr1/part-0000.parquet",
                    "min_pos": 1,
                    "max_pos": 2
                }]
            }"#,
        )
        .unwrap();
        let root_s = root.to_string_lossy().into_owned();
        let args = ld_args(&[
            "--genetic-data",
            &root_s,
            "--output",
            &root_s,
            "--r2",
            "0.1",
            "--partition-shard-rows",
            "1000",
            "--write-mode",
            "overwrite",
        ]);
        let error = execute_ld_report(&args, &Sourced::new(1, Source::Explicit))
            .expect_err("the CLI must refuse an overlapping sharded output");
        let message = error.to_string();
        assert!(
            message.starts_with("refusing to write output onto the input tree at "),
            "{message}"
        );
        assert_eq!(
            std::fs::read(chrom.join("part-0000.parquet")).unwrap(),
            b"genotype-shard"
        );
    }

    #[test]
    fn report_payload_records_all_by_all_without_inferring_it_from_window_r2() {
        let args = ld_args(&[
            "--genetic-data",
            "g.roar",
            "--output",
            "pairs.parquet",
            "--all-by-all",
            "--min-maf",
            "0.01",
            "--target-chromosomes",
            "21",
        ]);
        let payload = LdReportRun::from_args(&args, &Sourced::new(2, Source::Explicit))
            .unwrap()
            .payload(
                WriteMode::ErrorIfExists,
                Some(LdSampleSubsetProvenance::loaded("samples.txt", 4)),
                None,
            );
        assert!(payload.parameters.all_by_all);
        assert_eq!(payload.parameters.num_threads, 2);
        assert_eq!(payload.parameters.window_r2, Some(0.0));
        assert_eq!(payload.parameters.variant_qc.min_maf, Some(0.01));
        assert_eq!(
            payload.parameters.target_chromosomes,
            vec!["chr21".to_string()]
        );
        let subset = payload.parameters.sample_subset.clone().unwrap();
        assert_eq!(subset.path, "samples.txt");
        assert_eq!(subset.count, Some(4));
        let json = serde_json::to_value(&payload.parameters).unwrap();
        assert!(json.get("sample_ids").is_none());

        let gated = ld_args(&[
            "--genetic-data",
            "g.roar",
            "--output",
            "pairs.parquet",
            "--r2",
            "0.0",
        ]);
        let gated = LdReportRun::from_args(&gated, &Sourced::new(1, Source::Explicit))
            .unwrap()
            .payload(WriteMode::ErrorIfExists, None, None);
        assert!(!gated.parameters.all_by_all);
        assert_eq!(gated.parameters.window_r2, Some(0.0));
        assert!(gated.parameters.sample_subset.is_none());
    }

    fn skip_args(output: &std::path::Path, extra: &[&str]) -> LdArgs {
        let output = output.to_str().unwrap();
        let mut argv = vec![
            "--genetic-data",
            "/does/not/exist.roar",
            "--output",
            output,
            "--r2",
            "0.2",
            "--write-mode",
            "append-skip-existing",
        ];
        argv.extend_from_slice(extra);
        ld_args(&argv)
    }

    #[test]
    fn single_file_skip_is_refused_before_the_sidecar_or_any_input() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("out");

        let err = execute_ld_report(
            &skip_args(&root.join("pairs.parquet"), &[]),
            &Sourced::new(1, Source::Explicit),
        )
        .expect_err("a single file has no unit to skip");

        assert_eq!(
            err.to_string(),
            "ld: --write-mode append-skip-existing is not supported for single-file output; \
             supported: error-if-exists, overwrite"
        );
        assert!(!root.exists(), "a refused run writes no sidecar");
    }

    #[test]
    fn sharded_skip_is_admitted_and_reaches_the_input() {
        let temp = tempfile::tempdir().unwrap();

        let err = execute_ld_report(
            &skip_args(temp.path(), &["--partition-shard-rows", "100"]),
            &Sourced::new(1, Source::Explicit),
        )
        .expect_err("the genotype dataset does not exist");

        assert!(!err.to_string().contains("not supported"), "{err}");
        assert!(temp.path().join("metadata").is_dir(), "the session opened");
    }

    /// Three polymorphic variants on each of `chromosomes`.
    fn chromosome_dataset(root: &std::path::Path, chromosomes: &[&str]) -> String {
        use empiroar_core::genetic_utils::ETXRoaringGenotype;
        let samples: Vec<String> = (0..40).map(|i| format!("S{i}")).collect();
        let patterns: [fn(u32) -> u32; 3] = [|i| i % 3, |i| (i / 7) % 3, |i| (i / 3) % 2];
        let genotypes: Vec<ETXRoaringGenotype> = chromosomes
            .iter()
            .flat_map(|chrom| {
                patterns.iter().enumerate().map(move |(k, dosage)| {
                    let mut g = ETXRoaringGenotype::new(format!("{chrom}:{}:A:G", 100 * (k + 1)));
                    for i in 0..40 {
                        match dosage(i) {
                            1 => g.hets.add(i),
                            2 => g.encoded_homs.add(i),
                            _ => {}
                        }
                    }
                    g
                })
            })
            .collect();
        let path = root.join("geno.roar").to_str().unwrap().to_string();
        ParquetGenotypeRepository::build_dataset(&genotypes, samples)
            .output_path(&path)
            .description("ld sharded skip")
            .rows_per_batch(10)
            .batches_per_file(1)
            .build()
            .unwrap();
        path
    }

    #[test]
    fn sharded_skip_keeps_an_occupied_shard_and_writes_the_free_one() {
        let temp = tempfile::tempdir().unwrap();
        let dataset = chromosome_dataset(temp.path(), &["chr1", "chr2"]);
        let output = temp.path().join("pairs");
        let occupied = output.join("chrom=chr1").join("part-0000.parquet");
        std::fs::create_dir_all(occupied.parent().unwrap()).unwrap();
        std::fs::write(&occupied, b"kept").unwrap();
        let args = ld_args(&[
            "--genetic-data",
            &dataset,
            "--output",
            output.to_str().unwrap(),
            "--all-by-all",
            "--partition-shard-rows",
            "100",
            "--write-mode",
            "append-skip-existing",
        ]);

        let summary = execute_ld_report(&args, &Sourced::new(1, Source::Explicit)).unwrap();

        assert_eq!(summary.skipped_partitions, 1);
        assert_eq!(std::fs::read(&occupied).unwrap(), b"kept");
        let written: Vec<_> = std::fs::read_dir(output.join("chrom=chr2"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .filter(|name| name.to_string_lossy().ends_with(".parquet"))
            .collect();
        assert!(!written.is_empty(), "the free chromosome is written");
    }

    fn sharded_skip_run(
        dataset: &str,
        output: &std::path::Path,
        target: &str,
    ) -> Result<LdReportSummary, Box<dyn Error>> {
        let args = ld_args(&[
            "--genetic-data",
            dataset,
            "--output",
            output.to_str().unwrap(),
            "--all-by-all",
            "--partition-shard-rows",
            "100",
            "--write-mode",
            "append-skip-existing",
            "--target-chromosomes",
            target,
        ]);
        execute_ld_report(&args, &Sourced::new(1, Source::Explicit))
    }

    fn partition_dirs(output: &std::path::Path) -> Vec<String> {
        let mut dirs: Vec<String> = std::fs::read_dir(output)
            .map(|entries| {
                entries
                    .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                    .filter(|name| name.starts_with("chrom="))
                    .collect()
            })
            .unwrap_or_default();
        dirs.sort();
        dirs
    }

    #[test]
    fn bare_target_chromosome_selects_the_chr_prefixed_partition() {
        let temp = tempfile::tempdir().unwrap();
        let dataset = chromosome_dataset(temp.path(), &["chr21", "chr22"]);
        let output = temp.path().join("pairs");

        let summary = sharded_skip_run(&dataset, &output, "21").unwrap();

        assert_eq!(summary.per_chromosome.len(), 1);
        assert_eq!(summary.per_chromosome[0].chromosome, "chr21");
        assert!(summary.total_pairs > 0);
        assert_eq!(partition_dirs(&output), ["chrom=chr21"]);
    }

    #[test]
    fn absent_target_chromosome_is_refused_before_any_claim_is_written() {
        let temp = tempfile::tempdir().unwrap();
        let dataset = chromosome_dataset(temp.path(), &["chr21", "chr22"]);
        let output = temp.path().join("pairs");

        let err = sharded_skip_run(&dataset, &output, "Y").unwrap_err();

        assert_eq!(
            err.to_string(),
            "--target-chromosomes: 'chrY' is not in the dataset. \
             Dataset chromosomes: chr21, chr22."
        );
        assert!(
            partition_dirs(&output).is_empty(),
            "no chrom= claim written"
        );
    }

    #[derive(Parser)]
    struct LdPruneTestCli {
        #[command(flatten)]
        args: LdPruneArgs,
    }

    fn chromosome_stats(chromosome: &str) -> parquet_ld::LdChromosomeStats {
        parquet_ld::LdChromosomeStats {
            chromosome: chromosome.to_string(),
            input: 120,
            qc_pass: 100,
            dropped_qc: 20,
            pairs_emitted: 340,
            unique_variants: 90,
            comparisons: 4950,
            dense_packed_pairs: 4000,
            dense_packed_missing_pairs: 500,
            bitset_missing_pairs: 300,
            sparse_pairs: 150,
            r2_bound_skipped: 12,
        }
    }

    #[test]
    fn ld_report_golden_sidecars() {
        let args = ld_args(&[
            "--genetic-data",
            "/data/cohort.roar",
            "--output",
            "/results/ld/pairs.parquet",
            "--r2",
            "0.2",
            "--window-dprime",
            "0.5",
            "--metrics",
            "r2,dprime",
            "--min-maf",
            "0.01",
            "--include-samples",
            "/data/unrelated.txt",
            "--target-chromosomes",
            "21,22",
        ]);
        let run = LdReportRun::from_args(&args, &Sourced::new(4, Source::Explicit)).unwrap();
        let summary = LdReportSummary {
            window_kb: args.window_kb,
            window_variants: args.window_variants,
            window_r2: Some(0.2),
            window_dprime: Some(0.5),
            window_dprime_minor: None,
            window_dprime_signed: None,
            metrics: args.metrics,
            dense_fast_path: args.dense_fast_path,
            dense_fast_path_enabled: true,
            pack_mode: args.ld_pack_mode,
            sample_count_for_ld: 25,
            total_input: 240,
            total_dropped_qc: 40,
            total_qc_pass: 200,
            total_pairs: 680,
            total_unique_variants: 180,
            total_comparisons: 9900,
            total_r2_bound_skipped: 24,
            r2_bound_skip: R2BoundSkip::Off,
            index_variants_requested: 0,
            index_variants_matched: 0,
            index_variants_missing: Vec::new(),
            per_chromosome: vec![chromosome_stats("21"), chromosome_stats("22")],
            elapsed_seconds: 3.25,
            package_version: "0.0.0-fixture".to_string(),
            skipped_partitions: 0,
        };
        let golden = Golden::new(
            "ld",
            LD_RUN,
            include_str!("../../../schemas/ld_run_metadata.schema.json"),
        )
        .with_parameter_report(
            ld_parameter_report(
                &args,
                &empiroar_settings::Sourced::new(4, empiroar_settings::Source::Explicit),
            )
            .expect("ld report"),
        );
        golden.completed(RunReport::ok(run.payload(
            WriteMode::ErrorIfExists,
            Some(LdSampleSubsetProvenance::loaded("/data/unrelated.txt", 25)),
            Some(summary),
        )));
        let failed = golden.failed(|| {
            run.payload(
                WriteMode::ErrorIfExists,
                Some(LdSampleSubsetProvenance::path_only("/data/unrelated.txt")),
                None,
            )
        });
        assert!(failed["analysis_specific"].get("summary").is_none());
        assert!(failed["analysis_specific"]["parameters"]["sample_subset"]
            .get("count")
            .is_none());
    }

    fn prune_summary(sample_set_id: &str, source_path: &str) -> SampleSetSummary {
        SampleSetSummary {
            sample_set_id: sample_set_id.to_string(),
            r2_threshold: 0.1,
            window_kb: 500,
            window_variants: 50,
            prune_mode: PruneMode::Greedy,
            prune_batch_size: 64,
            prune_prefetch_depth: 2,
            prune_decode_width: 4,
            prune_tile_blocks: 0,
            prune_tile_halo_blocks: 0,
            prune_wave_blocks: 0,
            dense_fast_path: DenseFastPath::On,
            dense_fast_path_enabled: true,
            tie_break: "lower_position".to_string(),
            source_path: source_path.to_string(),
            sample_count_for_ld: 30,
            variant_qc: SampleSetVariantQcConfig {
                min_maf: Some(0.05),
                ..SampleSetVariantQcConfig::default()
            },
            total_input: 200,
            total_qc_pass: 180,
            total_kept: 60,
            total_pruned: 120,
            per_chromosome: vec![(
                "21".to_string(),
                ld_prune::ChromosomeStats {
                    input: 200,
                    qc_pass: 180,
                    kept: 60,
                    pruned: 120,
                    comparisons: 1500,
                    skipped_dead: 30,
                    dense_packed_variants: 170,
                    dense_packed_pairs: 1200,
                    dense_packed_missing_pairs: 100,
                    sparse_pairs: 200,
                    miss_bitset_variants: 10,
                    bitset_missing_pairs: 50,
                    rounds: 3,
                    r2_bound_skipped: 5,
                    // The write receipts a real run records for this
                    // chromosome, relative to the envelope's output root.
                    receipt: PruneReceipt {
                        prune_in_path: format!("sample_set_id={sample_set_id}/chrom=21/prune.in"),
                        prune_out_path: format!("sample_set_id={sample_set_id}/chrom=21/prune.out"),
                        clusters_path: format!(
                            "sample_set_id={sample_set_id}/chrom=21/clusters.tsv"
                        ),
                    },
                },
            )],
            elapsed_seconds: 1.5,
            package_version: "0.0.0-fixture".to_string(),
            pruned_at_utc: "2026-01-01T00:00:01Z".to_string(),
        }
    }

    #[test]
    fn ld_prune_golden_sidecars() {
        let args = LdPruneTestCli::try_parse_from([
            "ld-prune",
            "--genetic-data",
            "/data/cohort.roar",
            "--output",
            "/results/ld-prune",
            "--r2",
            "0.1",
            "--window-kb",
            "500",
            "--window-variants",
            "50",
            "--min-maf",
            "0.05",
            "--sample-set",
            "EUR=/data/eur.txt",
            "--sample-set",
            "AFR=/data/afr.txt",
            "--variant-list",
            "/data/panel.txt",
            "--target-chromosomes",
            "21",
        ])
        .expect("ld-prune clap")
        .args;
        let config = ld_prune_config_from_args(args, &Sourced::new(4, Source::Explicit)).unwrap();
        let golden = Golden::new(
            "ld-prune",
            LD_PRUNE_RUN,
            include_str!("../../../schemas/ld_prune_run_metadata.schema.json"),
        )
        .with_parameter_report(ld_prune_parameter_report(&config).expect("ld-prune report"));
        golden.completed(RunReport::ok(ld_prune_payload(
            &config,
            WriteMode::ErrorIfExists,
            None,
            vec![
                prune_summary("EUR", "/data/eur.txt"),
                prune_summary("AFR", "/data/afr.txt"),
            ],
            0,
        )));
        let failed = golden
            .failed(|| ld_prune_payload(&config, WriteMode::ErrorIfExists, None, Vec::new(), 0));
        assert_eq!(
            failed["analysis_specific"]["parameters"]["sample_set_files"][1]["path"],
            "/data/afr.txt"
        );
    }
}
