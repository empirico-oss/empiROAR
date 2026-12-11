//! Variant QC / filter / sample QC orchestration entry points.

use std::error::Error;
use std::time::{Duration, Instant};

use log::{info, warn};

use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::chromosome_request::resolve_chromosome_request;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_identity::sample_utils::{SampleIndex, SampleSet};
use empiroar_identity::variant_utils::RegionalInterval;
use empiroar_runtime::resource_profile::{
    write_resource_profile_timeseries, ResourceProfileConfig, ResourceProfileSession,
};
use empiroar_runtime::run_metadata::{RunAnnotations, RunReport, RunSession};
use empiroar_storage::{self, WriteMode, WriteModeSupport};

use empiroar_genotype_io::parquet_utils::ClaimOwner;

use crate::variant_qc_output::{
    chromosomes_to_claim, claim_variant_qc_chromosomes, write_variant_qc_results,
    PartitionedQcMetric,
};

use crate::parameter_report::VariantQcInvocation;
use crate::run_metadata::{sample_qc_payload, variant_qc_payload, SAMPLE_QC_RUN, VARIANT_QC_RUN};
use crate::sample_qc::{run_sample_qc, MemoryBudget, SampleQcOutcome, SampleQcRunnerConfig};
use crate::sample_qc_output::{
    prepare_sample_qc_partitions, sample_qc_partitioned_schema, write_sample_qc_partition,
};
use crate::sample_qc_report::sample_qc_parameter_report;
use crate::variant_qc::{StorageCodingContext, VariantQCConfig, VariantQCRunner};
use crate::variant_qc_timing::PhaseTimer;

#[derive(Debug, Clone)]
pub struct VariantQcConfig {
    pub genetic_data_path: String,
    pub output_path: String,
    pub num_threads: usize,
    pub hwe_enabled: bool,
    pub batch_size: usize,
    pub sample_sets: Vec<SampleSetConfig>,
    pub include_sample_ids: bool,
    pub include_missing_sample_ids: bool,
    pub include_ref_sample_ids: bool,
    pub variant_list_file: Option<String>,
    /// `--region` intervals. Empty keeps every position. Row groups outside
    /// every interval are not read; with a variant list a row must satisfy both.
    pub regions: Vec<RegionalInterval>,
    /// ROAR chromosome partitions to read. Empty means every chromosome.
    pub chromosomes: Vec<String>,
    /// How existing `(sample_set_id, chrom)` partitions are handled.
    pub write_mode: WriteMode,
    /// Run id, description, and tags persisted on the envelope.
    pub annotations: RunAnnotations,
}

#[derive(Debug, Clone)]
pub struct SampleSetConfig {
    pub name: String,
    pub sample_file: Option<String>,
    pub sample_indices: Option<Vec<u32>>,
    pub all_samples: bool,
}

/// Resolve each [`SampleSetConfig`] against the dataset's stored cohort.
///
/// A named file set that matches nobody stays an empty bitmap.
/// [`SampleSet::from_sample_ids`] warns and continues, which variant-qc
/// relies on. sample-qc uses [`resolve_sample_qc_sample_sets`], which refuses
/// that case before any partition directory is created.
pub(crate) fn resolve_sample_sets(
    configs: &[SampleSetConfig],
    sample_index: &SampleIndex,
) -> Result<Vec<SampleSet>, Box<dyn Error>> {
    resolve_sample_sets_inner(configs, sample_index, false)
}

/// sample-qc resolution. A named file set whose ids miss the dataset entirely
/// is an error. variant-qc keeps [`resolve_sample_sets`].
fn resolve_sample_qc_sample_sets(
    configs: &[SampleSetConfig],
    sample_index: &SampleIndex,
) -> Result<Vec<SampleSet>, Box<dyn Error>> {
    resolve_sample_sets_inner(configs, sample_index, true)
}

fn resolve_sample_sets_inner(
    configs: &[SampleSetConfig],
    sample_index: &SampleIndex,
    refuse_empty_named_file: bool,
) -> Result<Vec<SampleSet>, Box<dyn Error>> {
    let mut sample_sets = Vec::with_capacity(configs.len());
    for sample_set_config in configs {
        info!("Creating sample set: {}", sample_set_config.name);

        let sample_set = if sample_set_config.all_samples {
            let total_samples = sample_index.len() as u32;
            info!("   Using all {} samples", total_samples);
            SampleSet::all_samples(total_samples, sample_set_config.name.clone())
        } else if let Some(ref sample_file) = sample_set_config.sample_file {
            info!("   Loading sample IDs from file: {}", sample_file);
            let sample_ids =
                empiroar_identity::sample_set_config::read_sample_ids_from_file(sample_file)?;
            info!("   Found {} sample IDs in file", sample_ids.len());
            let sample_set = SampleSet::from_sample_ids(
                &sample_ids,
                sample_index,
                sample_set_config.name.clone(),
            )?;
            if refuse_empty_named_file && sample_set.sample_count() == 0 {
                let requested = sample_ids.first().map(String::as_str).unwrap_or("(none)");
                let dataset = sample_index
                    .sample_ids()
                    .first()
                    .map(|id| id.as_ref())
                    .unwrap_or("(none)");
                return Err(format!(
                    "sample-qc: sample set '{}' from '{sample_file}' requested '{requested}' but the dataset sample ids include '{dataset}', and none matched",
                    sample_set_config.name
                )
                .into());
            }
            sample_set
        } else if let Some(ref indices) = sample_set_config.sample_indices {
            info!("   Using {} provided sample indices", indices.len());
            SampleSet::from_indices(indices, sample_set_config.name.clone())
        } else {
            return Err("Invalid sample set configuration: must specify sample_file, sample_indices, or all_samples".into());
        };

        info!(
            "   Sample set '{}' created with {} samples",
            sample_set.sample_set_id,
            sample_set.sample_count()
        );
        sample_sets.push(sample_set);
    }
    Ok(sample_sets)
}

pub fn execute_variant_filter(
    config: crate::variant_filter::VariantFilterConfig,
) -> Result<(), Box<dyn Error>> {
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        config.write_mode,
        "variant-filter",
        "per-chromosome ROAR parts",
    )?
    .mode();
    let resource_profile_config = ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: Duration::from_secs_f64(config.resource_profile_interval_seconds),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    };
    let resource_profile_session = ResourceProfileSession::start(resource_profile_config);
    let output_path = config.output_path.clone();
    let runner = crate::variant_filter::VariantFilterRunner::admitted(config, write_mode);
    let decode_io_at_start = empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot::capture();
    let executed = runner.execute();
    let decode = empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot::capture()
        .delta(&decode_io_at_start);
    log::debug!("{}", decode.summary_line());
    let result = match executed {
        Ok(result) => result,
        Err(err) => {
            resource_profile_session.abort();
            return Err(err);
        }
    };
    let resource_profile_outcome = resource_profile_session.finish();

    empiroar_core::cancel::check_cancelled()?;

    if let (Some(timeseries_path), Some(samples)) = (
        resource_profile_outcome.output_timeseries_path.as_deref(),
        resource_profile_outcome.samples.as_deref(),
    ) {
        let timeseries_result = empiroar_storage::create_storage_backend(timeseries_path)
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
    crate::variant_filter::write_filtered_metadata_run_metrics(
        &output_path,
        result.elapsed_seconds,
        resource_profile_outcome.summary,
    )?;

    info!("Variant filter summary:");
    info!("  Output: {}", output_path);
    info!(
        "  Samples: {} -> {} ({} removed)",
        result.total_samples_input,
        result.total_samples_output,
        result
            .total_samples_input
            .saturating_sub(result.total_samples_output)
    );
    if let Some(stats) = &result.filter_stats {
        info!(
            "  Variants: {} -> {} ({} filtered)",
            stats.total_input,
            stats.passed,
            stats.total_filtered()
        );
    }
    if write_mode == WriteMode::AppendSkipExisting || result.filter_stats.is_none() {
        // The committed total can include rows from earlier runs.
        info!(
            "  Variants in output dataset: {}",
            result.total_variants_output
        );
    }
    info!("  Time: {:.2}s", result.elapsed_seconds);

    if let Some(stats) = result.filter_stats {
        info!("  Filter tally: {}", stats.to_filter_tally());
        info!("  Filter breakdown:");
        if stats.rejected_by_invalid_id > 0 {
            info!("    - Invalid ID: {}", stats.rejected_by_invalid_id);
        }
        info!("    - Variant list: {}", stats.rejected_by_variant_list);
        info!("    - Region: {}", stats.rejected_by_region);
        info!("    - MAC: {}", stats.rejected_by_mac);
        info!("    - MAF: {}", stats.rejected_by_maf);
        info!("    - Missingness: {}", stats.rejected_by_missingness);
        info!("    - HWE: {}", stats.rejected_by_hwe);
    }

    Ok(())
}

/// Run variant QC under a run session.
///
/// The sidecar follows [`VariantQcConfig::write_mode`], and that check runs
/// before any result partition is written. Result partitions are
/// `sample_set_id=<id>/chrom=<chrom>/`, the same two levels a ROAR dataset
/// uses, and the same mode decides each of them.
///
/// An empty occurrence set records every report entry as default or derived.
/// Call [`execute_variant_qc_analysis_with_occurrences`] when the CLI or
/// Python boundary captured a set.
pub fn execute_variant_qc_analysis(config: VariantQcConfig) -> Result<(), Box<dyn Error>> {
    execute_variant_qc_invocation(VariantQcInvocation::from_config(config))
}

/// [`execute_variant_qc_analysis`] with the boundary occurrence set.
pub fn execute_variant_qc_analysis_with_occurrences(
    config: VariantQcConfig,
    explicit: std::collections::BTreeSet<String>,
    source: empiroar_runtime::parameter_report::ParameterSource,
    threads_explicit: bool,
) -> Result<(), Box<dyn Error>> {
    execute_variant_qc_invocation(VariantQcInvocation {
        config,
        explicit,
        source,
        threads_explicit,
    })
}

/// Refuse a zero batch size, which a direct config can pass past the CLI's `--batch-size` range.
fn refuse_an_empty_batch(batch_size: usize) -> Result<(), Box<dyn Error>> {
    if batch_size == 0 {
        return Err("--batch-size must be at least 1: a batch holds at least one variant".into());
    }
    Ok(())
}

fn execute_variant_qc_invocation(invocation: VariantQcInvocation) -> Result<(), Box<dyn Error>> {
    let config = &invocation.config;
    refuse_an_empty_batch(config.batch_size)?;
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        config.write_mode,
        "variant-qc",
        "per-(sample set, chromosome) partitions",
    )?
    .mode();
    let report = invocation
        .parameter_report()
        .map_err(|error| format!("variant-qc parameter report: {error}"))?;
    let opened = RunSession::open(
        VARIANT_QC_RUN,
        config.annotations.clone(),
        config.output_path.trim_end_matches('/'),
        write_mode,
    );
    let session = match opened {
        Ok(session) => session,
        Err(error) => {
            report.log(
                "variant-qc",
                config.annotations.run_id.as_ref().map(|id| id.as_str()),
            );
            return Err(error.into());
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("variant-qc", Some(session.run_id().as_str()));
    session.run(
        |_| {
            let (results, written) = execute_variant_qc_analysis_inner(config, write_mode)?;
            Ok((
                (),
                RunReport::ok(variant_qc_payload(config, Some((&results, &written)))),
            ))
        },
        || variant_qc_payload(config, None),
    )
}

fn execute_variant_qc_analysis_inner(
    config: &VariantQcConfig,
    write_mode: WriteMode,
) -> Result<
    (
        crate::variant_qc::VariantQCResults,
        crate::variant_qc_output::QcWriteReport,
    ),
    Box<dyn Error>,
> {
    let start_time = Instant::now();
    let timer = PhaseTimer::new();

    let repo_g = timer.start();
    let genotype_repo = ParquetGenotypeRepository::new(&config.genetic_data_path)?;
    let sample_index = std::sync::Arc::clone(genotype_repo.sample_index());
    timer.stop("setup.repo_open", repo_g);
    info!("Loaded {} sample IDs from genetic data", sample_index.len());
    let requested_chromosomes = resolve_chromosome_request(
        "--chromosomes",
        &config.chromosomes,
        &genotype_repo.dataset_chromosomes(),
    )?;

    let sample_sets_g = timer.start();
    let sample_sets = resolve_sample_sets(&config.sample_sets, &sample_index)?;
    timer.stop("setup.sample_sets", sample_sets_g);

    let sample_id_options = if config.include_sample_ids {
        info!(
            "  - Sample ID lists: het, hom_alt{}{}",
            if config.include_missing_sample_ids {
                ", missing"
            } else {
                ""
            },
            if config.include_ref_sample_ids {
                ", hom_ref"
            } else {
                ""
            }
        );
        Some(crate::variant_qc::SampleIdOptions {
            all_sample_ids: sample_index
                .sample_ids()
                .iter()
                .map(|id| id.to_string())
                .collect(),
            include_missing: config.include_missing_sample_ids,
            include_ref: config.include_ref_sample_ids,
        })
    } else {
        None
    };

    let vf_g = timer.start();
    let variant_filter = match config.variant_list_file {
        Some(ref path) => {
            let filter = empiroar_identity::variant_utils::VariantFilter::from_file(path)?;
            info!("  - Variant filter: loaded from {}", path);
            Some(filter)
        }
        None => None,
    };
    timer.stop("setup.variant_filter_load", vf_g);

    let qc_config = VariantQCConfig {
        num_threads: Some(config.num_threads),
        hwe_enabled: config.hwe_enabled,
        batch_size: config.batch_size,
        sample_id_options,
    };

    let base_path = config.output_path.trim_end_matches('/');
    let storage = empiroar_storage::create_storage_backend(base_path)
        .map_err(|e| format!("Failed to create storage backend: {}", e))?;
    // AppendSkipExisting is the mode two jobs share one output under. Stake
    // every chromosome this run will write before genotypes are read, including
    // when `--chromosomes` was omitted and the names come from the open dataset.
    if write_mode == WriteMode::AppendSkipExisting {
        let sample_set_ids: Vec<String> = sample_sets
            .iter()
            .map(|set| set.sample_set_id.clone())
            .collect();
        let chromosomes = chromosomes_to_claim(
            &requested_chromosomes,
            &genotype_repo.metadata.file_mappings,
        );
        claim_variant_qc_chromosomes(
            storage.as_ref(),
            base_path,
            &sample_set_ids,
            &chromosomes,
            &ClaimOwner::from_env(),
        )?;
    }

    let storage_coding = StorageCodingContext {
        dataset_coding: DatasetGenotypeCoding::from_dataset_metadata(
            genotype_repo.metadata.minor_allele_encoded,
            genotype_repo.metadata.reference_used,
        ),
        master_n_samples: genotype_repo.metadata.sample_ids.len() as u32,
    };
    let runner = VariantQCRunner::new(&genotype_repo, qc_config, storage_coding);

    info!(
        "Running variant QC analysis on {} sample sets...",
        sample_sets.len()
    );
    let analysis_g = timer.start();
    let chromosomes = if requested_chromosomes.is_empty() {
        None
    } else {
        Some(requested_chromosomes.as_slice())
    };
    let decode_io_at_start = empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot::capture();
    let results = runner.run_qc_analysis_with_timer(
        &sample_sets,
        variant_filter.as_ref(),
        chromosomes,
        &config.regions,
        &timer,
    )?;
    let decode = empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot::capture()
        .delta(&decode_io_at_start);
    log::debug!("{}", decode.summary_line());
    timer.stop("analysis.total", analysis_g);

    let elapsed = start_time.elapsed();
    info!("Variant QC analysis completed in {:.2?}", elapsed);
    info!("Analysis Summary:");
    info!(
        "   Total variants processed: {}",
        results.total_variants_processed
    );
    info!("   Total metrics generated: {}", results.metrics.len());
    info!(
        "   Processing time: {:.2}s",
        results.processing_time_ms as f64 / 1000.0
    );

    info!(
        "Exporting results under {} as sample_set_id/chrom partitions ({})",
        base_path, write_mode
    );

    let write_g = timer.start();
    let rows: Vec<PartitionedQcMetric<'_>> = results
        .metrics
        .iter()
        .map(|metric| PartitionedQcMetric {
            chrom: metric.chrom.as_str(),
            metric,
        })
        .collect();
    let report = write_variant_qc_results(storage.as_ref(), base_path, &rows, write_mode)?;
    timer.stop("output.storage_write", write_g);
    info!(
        "Results exported: {} rows written, {} partitions skipped",
        report.rows_written, report.skipped_partitions
    );

    if !results.metrics.is_empty() {
        info!("Summary Statistics:");
        for sample_set in &sample_sets {
            let set_metrics: Vec<_> = results
                .metrics
                .iter()
                .filter(|m| m.sample_set_id == sample_set.sample_set_id)
                .collect();

            if !set_metrics.is_empty() {
                let avg_maf: f64 =
                    set_metrics.iter().map(|m| m.maf).sum::<f64>() / set_metrics.len() as f64;
                let avg_missingness: f64 = set_metrics
                    .iter()
                    .map(|m| m.n_missing as f64 / (m.n_missing + m.n_not_missing) as f64)
                    .sum::<f64>()
                    / set_metrics.len() as f64;

                info!(
                    "   Sample Set '{}': {} variants, avg MAF = {:.4}, avg missingness = {:.4}",
                    sample_set.sample_set_id,
                    set_metrics.len(),
                    avg_maf,
                    avg_missingness
                );
            }
        }
    }

    timer.report("variant_qc");

    Ok((results, report))
}

#[derive(Debug, Clone)]
pub struct SampleQcConfig {
    pub genetic_data_path: String,
    pub output_path: String,
    pub num_threads: usize,
    pub batch_size: usize,
    pub sample_sets: Vec<SampleSetConfig>,
    pub variant_list_file: Option<String>,
    /// ROAR chromosome partitions to read. Empty means every chromosome.
    pub chromosomes: Vec<String>,
    /// Accumulator budget in MiB. `None` sizes it from usable RAM.
    pub memory_mib: Option<usize>,
    /// How existing `sample_set_id` partitions are handled.
    pub write_mode: WriteMode,
    pub annotations: RunAnnotations,
}

/// What a sample-qc run wrote.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SampleQcWriteReport {
    pub rows_written: usize,
    /// Sample sets `append-skip-existing` declined; they are not computed.
    pub skipped_sample_sets: usize,
}

/// Run sample QC under a run session.
///
/// Write-mode policy for every `sample_set_id=<id>/` partition is applied
/// before any genotype is read, so `error-if-exists` fails fast and a set that
/// `append-skip-existing` declines costs nothing.
///
/// An empty occurrence set records every report entry as default. Call
/// [`execute_sample_qc_analysis_with_occurrences`] when the CLI or Python
/// boundary captured a set.
pub fn execute_sample_qc_analysis(config: SampleQcConfig) -> Result<(), Box<dyn Error>> {
    execute_sample_qc_analysis_with_occurrences(
        config,
        std::collections::BTreeSet::new(),
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        false,
    )
}

/// [`execute_sample_qc_analysis`] with the boundary occurrence set.
pub fn execute_sample_qc_analysis_with_occurrences(
    config: SampleQcConfig,
    explicit: std::collections::BTreeSet<String>,
    source: empiroar_runtime::parameter_report::ParameterSource,
    threads_explicit: bool,
) -> Result<(), Box<dyn Error>> {
    refuse_an_empty_batch(config.batch_size)?;
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        config.write_mode,
        "sample-qc",
        "per-sample-set partitions",
    )?
    .mode();
    // A direct config skips the CLI parser. Reject an id that cannot be a
    // Hive segment before the genotype repo opens and before
    // `prepare_sample_qc_partitions` creates a directory.
    for set in &config.sample_sets {
        empiroar_storage::partition_encoding::build_partition_segment(
            empiroar_storage::partition_columns::SAMPLE_SET_ID,
            &set.name,
        )
        .map_err(|e| format!("Invalid sample_set_id '{}': {e}", set.name))?;
    }
    let report = sample_qc_parameter_report(&config, &explicit, source, threads_explicit)
        .map_err(|error| format!("sample-qc parameter report: {error}"))?;
    let opened = RunSession::open(
        SAMPLE_QC_RUN,
        config.annotations.clone(),
        config.output_path.trim_end_matches('/'),
        write_mode,
    );
    let session = match opened {
        Ok(session) => session,
        Err(error) => {
            report.log(
                "sample-qc",
                config.annotations.run_id.as_ref().map(|id| id.as_str()),
            );
            return Err(error.into());
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("sample-qc", Some(session.run_id().as_str()));
    session.run(
        |_| {
            let (outcome, write_report) = execute_sample_qc_analysis_inner(&config, write_mode)?;
            Ok((
                (),
                RunReport::ok(sample_qc_payload(
                    &config,
                    Some((outcome.as_ref(), &write_report)),
                )),
            ))
        },
        || sample_qc_payload(&config, None),
    )
}

fn execute_sample_qc_analysis_inner(
    config: &SampleQcConfig,
    write_mode: WriteMode,
) -> Result<(Option<SampleQcOutcome>, SampleQcWriteReport), Box<dyn Error>> {
    let timer = PhaseTimer::new();

    let repo_g = timer.start();
    let genotype_repo = ParquetGenotypeRepository::new(&config.genetic_data_path)?;
    let sample_index = std::sync::Arc::clone(genotype_repo.sample_index());
    timer.stop("setup.repo_open", repo_g);
    let requested_chromosomes = resolve_chromosome_request(
        "--chromosomes",
        &config.chromosomes,
        &genotype_repo.dataset_chromosomes(),
    )?;

    let sample_sets_g = timer.start();
    let sample_sets = resolve_sample_qc_sample_sets(&config.sample_sets, &sample_index)?;
    timer.stop("setup.sample_sets", sample_sets_g);

    let variant_filter = match config.variant_list_file {
        Some(ref path) => Some(empiroar_identity::variant_utils::VariantFilter::from_file(
            path,
        )?),
        None => None,
    };

    let base_path = config.output_path.trim_end_matches('/');
    let storage = empiroar_storage::create_storage_backend(base_path)
        .map_err(|e| format!("Failed to create storage backend: {}", e))?;
    let table = sample_qc_partitioned_schema();
    let prepared = prepare_sample_qc_partitions(
        storage.as_ref(),
        base_path,
        &table,
        &sample_sets,
        write_mode,
    )?;

    let mut report = SampleQcWriteReport::default();
    let mut active_sets = Vec::new();
    let mut active_slots = Vec::new();
    for (set, slot) in sample_sets.into_iter().zip(prepared) {
        match slot {
            Some(slot) => {
                active_sets.push(set);
                active_slots.push(slot);
            }
            None => {
                info!(
                    "Sample set '{}' already has results; skipping ({})",
                    set.sample_set_id, write_mode
                );
                report.skipped_sample_sets += 1;
            }
        }
    }
    if active_sets.is_empty() {
        info!("Every sample set was skipped; no genotypes read");
        return Ok((None, report));
    }

    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        genotype_repo.metadata.minor_allele_encoded,
        genotype_repo.metadata.reference_used,
    );
    let chromosomes =
        (!requested_chromosomes.is_empty()).then_some(requested_chromosomes.as_slice());
    let analysis_g = timer.start();
    let decode_io_at_start = empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot::capture();
    let executed = run_sample_qc(
        &genotype_repo,
        coding,
        &active_sets,
        variant_filter.as_ref(),
        chromosomes,
        SampleQcRunnerConfig {
            num_threads: config.num_threads,
            batch_size: config.batch_size,
            budget: MemoryBudget::resolve(config.memory_mib),
        },
        &timer,
    );
    let decode = empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot::capture()
        .delta(&decode_io_at_start);
    log::debug!("{}", decode.summary_line());
    let outcome = executed?;
    timer.stop("analysis.total", analysis_g);
    info!(
        "Sample QC read {} variants in {:.2}s",
        outcome.totals().n_variants,
        outcome.processing_time_ms as f64 / 1000.0
    );

    let write_g = timer.start();
    for (k, (set, slot)) in active_sets.iter().zip(active_slots).enumerate() {
        report.rows_written += write_sample_qc_partition(
            storage.as_ref(),
            slot,
            &table,
            sample_index.sample_ids(),
            outcome.rows_for(k, set),
        )?;
    }
    timer.stop("output.storage_write", write_g);
    info!(
        "Results exported: {} rows written, {} sample sets skipped",
        report.rows_written, report.skipped_sample_sets
    );

    timer.report("sample_qc");
    Ok((Some(outcome), report))
}
