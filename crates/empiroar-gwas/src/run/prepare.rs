//! Pipeline preparation: open inputs and configure the streaming runner.

use super::partition_preflight::{
    preflight_existing_partitions, replace_planned_gwas_partitions,
    validate_resolved_partition_values,
};

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::Arc;

use log::{info, warn};

use empiroar_identity::sample_set_config::{
    create_sample_sets_from_configs, read_sample_ids_from_file,
};
use empiroar_identity::sample_utils::SampleSet;
use empiroar_repos::covariate_repo::{
    CovariateMissingnessMetadata, CovariateRepository, MissingCovariatePolicy,
    ParquetCovariateRepository,
};
use empiroar_repos::phenotype_repo::PhenotypeRepository;
use empiroar_repos::sample_intersection::{
    CountScope, CovariateIntersection, PhenotypeAvailability, SampleIntersectionResult,
};
use empiroar_runtime::run_metadata::RunSession;
use empiroar_storage::WriteMode;

use crate::streaming_runner::StreamingGwasRunner;
use crate::vectorized_batch_processor::FisherHeadline;
use crate::FeScoreRowMode;
use crate::VectorizedBatchConfig;

use super::cohort::{master_index_mask, resolve_configured_sample_sets, CandidateCovariateCohort};
use super::inputs::{
    loco_roots, open_covariates, refuse_overrides_rooting_no_set, InputsError, OpenedCovariates,
    OpenedInputs, PhenotypeTableOptions, RunInputs,
};
use super::reports::log_loco_scope;
use super::{setup_gwas_environment, GwasConfig, SharedRunHandles};

/// A configured streaming runner plus what the payload needs from its setup.
pub(crate) struct PreparedGwas {
    pub(crate) config: GwasConfig,
    pub(crate) write_mode: WriteMode,
    pub(crate) streaming_runner: StreamingGwasRunner,
    /// Shared id set the scan restricts to. `None` means no id restriction.
    /// Cloning the runner's copy clones the outer `Arc` only.
    pub(crate) variant_ids_to_load: Option<empiroar_identity::variant_utils::Allowlist>,
    pub(crate) work_manifest: Option<empiroar_storage::WorkManifest>,
    /// Chromosomes and phenotypes this run will write. Inline meta deletes
    /// that cross product under overwrite; a chromosome absent from the first
    /// list is not recomputed and is not deleted.
    pub(crate) planned_chromosomes: Vec<String>,
    pub(crate) planned_phenotype_ids: Vec<String>,
    pub(crate) final_storage: Arc<dyn empiroar_storage::StorageBackend>,
    pub(crate) found_covariates: Vec<String>,
    pub(crate) dropped_covariates: Vec<String>,
    pub(crate) intersection: SampleIntersectionResult,
    pub(crate) sample_set_inputs: Vec<crate::metadata::SampleSetInput>,
    pub(crate) sample_set_qc_metadata: Vec<crate::metadata::SampleSetVariantQcMetadata>,
    /// Variant lists resolved once the sample sets were known. Replaces the
    /// cohort-level entry settings snapshotted before inputs opened.
    pub(crate) variant_list_sources:
        Vec<empiroar_identity::variant_source::VariantListSourceProvenance>,
    /// Id count of the global `--variant-list` allowlist. Intervals do not
    /// count. `None` when the flag was absent.
    pub(crate) global_variant_id_count: Option<usize>,
    /// How an `append-skip-existing` resume treats the inline meta
    /// partitions. `None` for a run that is not a resume or has no meta.
    pub(crate) meta_resume: Option<super::meta_resume::MetaResume>,
}

/// What prepare leaves the run to do.
pub(crate) enum Prepared {
    /// Scan with this runner.
    Run(Box<PreparedGwas>),
    /// Every GWAS partition exists, so nothing is scanned; the inline meta
    /// partitions the resume replays, if any.
    Complete(Option<super::meta_resume::MetaResume>),
}

#[cfg(test)]
impl Prepared {
    /// The runner, or `None` when nothing is left to scan.
    pub(crate) fn into_run(self) -> Option<PreparedGwas> {
        match self {
            Self::Run(prepared) => Some(*prepared),
            Self::Complete(_) => None,
        }
    }
}

/// Refuse inline meta whose minimum exceeds the resolved sample-set count.
///
/// The string matches [`crate::meta::MetaSinkBuilder::build`] so a prepare
/// refusal and a later sink refusal stay aligned. Zero sample sets are a
/// separate check; this only refuses a minimum the cohort count cannot meet.
fn inline_meta_min_cohorts_within_sample_sets(
    min_cohorts: usize,
    n_sample_sets: usize,
) -> Result<(), Box<dyn Error>> {
    if min_cohorts > n_sample_sets {
        return Err(format!(
            "meta min-cohorts ({min_cohorts}) exceeds the number of cohorts ({n_sample_sets})"
        )
        .into());
    }
    Ok(())
}

/// The processor's Fisher headline rules, companion `fe_p_value` mode,
/// cross-ancestry trigger, and quantitative sample floor, projected from a
/// GWAS config.
#[derive(Debug, PartialEq)]
struct ProcessorPolicy {
    fisher: FisherHeadline,
    fe_score_row_mode: FeScoreRowMode,
    consistent_test_type_trigger_mcc: u32,
    min_qt_samples: usize,
}

impl ProcessorPolicy {
    fn from_config(config: &GwasConfig) -> Self {
        Self {
            fisher: FisherHeadline::default()
                .with_min_cell_count(config.min_cell_count_threshold)
                .with_sparse_fallback(config.fet_max_mac, config.fet_max_emcc),
            fe_score_row_mode: config.fe_score_row_mode,
            consistent_test_type_trigger_mcc: config.consistent_test_type_trigger_mcc,
            min_qt_samples: config.quantitative_sample_floor.get() as usize,
        }
    }
}

/// Open the inputs and configure the runner, or report that every output
/// partition already exists and there is no work left.
pub(crate) fn prepare_gwas_pipeline(
    config: GwasConfig,
    handles: SharedRunHandles,
    session: Option<&RunSession>,
    meta: Option<&super::execute::InlineMetaPlan>,
    write_mode: WriteMode,
) -> Result<Prepared, Box<dyn Error>> {
    config.validate_run()?;
    let inputs = RunInputs::resolve(&config, handles, PhenotypeTableOptions::default())
        .map_err(InputsError::into_error)?;
    prepare_gwas_pipeline_from(config, inputs, session, meta, write_mode)
}

/// [`prepare_gwas_pipeline`] of a validated config from inputs
/// [`RunInputs::resolve`] opened when a memory budget picks the slice
/// width.
pub(crate) fn prepare_gwas_pipeline_from(
    config: GwasConfig,
    inputs: RunInputs,
    session: Option<&RunSession>,
    meta: Option<&super::execute::InlineMetaPlan>,
    write_mode: WriteMode,
) -> Result<Prepared, Box<dyn Error>> {
    setup_gwas_environment(&config)?;

    let (inputs, cohort) = inputs.open(&config)?;
    let width = cohort.schedule.map(|schedule| schedule.width);
    let resolved_phenotype_ids = inputs.phenotype_plan.resolved_ids().to_vec();
    let (dataset_chromosomes, target_chromosomes) =
        (&inputs.dataset_chromosomes, &inputs.target_chromosomes);

    // Config-boundary validation: this is the authoritative choke point
    // for phenotype partition values. All resolution modes converge on
    // `resolved_phenotype_ids` here, including the auto-discovery path (no
    // `--phenotypes`), where raw schema column names bypass the CLI filter check
    // in `gwas_config_from_args`. Validating here means a bad phenotype id fails
    // at config time rather than aborting the run at its first write.
    validate_resolved_partition_values(
        empiroar_storage::partition_columns::PHENOTYPE_ID,
        &resolved_phenotype_ids,
    )?;

    if let Some(requested) = inputs.phenotype_plan.requested() {
        if !requested.is_empty() {
            info!(
                "Filtering to {} requested phenotypes ({} available after schema intersection)",
                requested.len(),
                resolved_phenotype_ids.len()
            );
        }
    }

    info!("Setting up results export to: {}", config.output_path);
    // The run's remote output root consumes the accepted storage policy;
    // a local root never consults the owner.
    let final_storage = empiroar_storage::create_storage_backend(&config.output_path)
        .map_err(|e| format!("Failed to create storage backend: {}", e))?;

    let partition_columns = empiroar_storage::partition_columns::gwas_partition_column_names();

    let sample_set_configs = cohort
        .sample_set_configs
        .or_try_open(|| resolve_configured_sample_sets(&config))?;
    refuse_overrides_rooting_no_set(&config, sample_set_configs.as_deref())?;

    let (work_manifest, planned_chromosomes, loco_load_scope, planned_phenotype_ids, meta_resume) =
        empiroar_runtime::span_block!("commands.execute_gwas_analysis.preflight_skip_check", {
            // Two distinct non-answers, neither of which may be laundered into
            // an empty set: `None` means the scan was not performed (every
            // consumer below branches on the `Option`, not on emptiness), and a
            // failed listing propagates rather than degrading, because an empty
            // set would make the error-if-exists check miss its conflict and the
            // skip-existing manifest rewrite completed partitions.
            //
            // One work filter owns the scanned set for every preflight below,
            // so the scan result is moved in here once instead of being cloned
            // per consumer. The `error-if-exists` check refuses when the
            // filter's intersection of the scanned partitions with this run's
            // planned cross product is non-empty, and the skip manifest is its
            // complement over the same product.
            // Keys are spelled by `build_partition_key`, byte-identical to
            // what the scan and the writer emit, so a planned leaf can never
            // be misjudged as a different key.
            let existing_filter =
                preflight_existing_partitions(&config, &partition_columns, final_storage.as_ref())
                    .map_err(|e| -> Box<dyn Error> { e })?
                    .map(|existing| {
                        empiroar_storage::PartitionWorkFilter::new(
                            existing,
                            partition_columns.to_vec(),
                        )
                    });

            let sample_set_ids: Vec<String> = match sample_set_configs.as_deref() {
                Some(configs) => configs.iter().map(|c| c.sample_set_id.clone()).collect(),
                None => vec!["all_samples".to_string()],
            };

            // Config-boundary validation: sample sets sourced from a
            // config file bypass the CLI choke point in `gwas_config_from_args`,
            // so validate every resolved id here before any partition is written.
            // Uses the writer's rule (charset + reserved-sentinel rejection).
            validate_resolved_partition_values(
                empiroar_storage::partition_columns::SAMPLE_SET_ID,
                &sample_set_ids,
            )?;

            // Inline meta's sink rejects `meta_min_cohorts` above the cohort
            // count, but only after this block replaces planned GWAS
            // partitions under overwrite. Refuse the same condition here,
            // against the ids overwrite would delete, so a one-cohort run
            // with the default of 2 cannot erase existing output and then
            // fail. `None` is a GWAS-only run and is not checked. The sink
            // builder keeps the same refusal for replay and any path that
            // builds a sink without this preflight.
            if let Some(plan) = meta {
                inline_meta_min_cohorts_within_sample_sets(
                    plan.context.min_cohorts,
                    sample_set_ids.len(),
                )?;
            }

            let chromosomes: Vec<String> = if target_chromosomes.is_all() {
                dataset_chromosomes.clone()
            } else {
                target_chromosomes.as_slice().to_vec()
            };

            // Config-boundary validation: `chrom` is data-derived (from
            // `--target-chromosomes` or the genotype metadata), not covered by
            // the CLI checks, yet it also reaches `PartitionConfig::build_segment`,
            // which rejects a bad value mid-write. Canonical spelling is already
            // guaranteed by `resolve_chromosome_request`; this is the charset and
            // reserved-sentinel check, failing before any compute is spent.
            validate_resolved_partition_values(
                empiroar_storage::partition_columns::CHROM,
                &chromosomes,
            )?;

            // `error-if-exists` refuses only the partitions this run plans
            // to write — the same planned cross product `overwrite` replaces
            // and `append-skip-existing` skips at — so a run that adds
            // phenotypes or chromosomes to a sample set that already holds
            // other results succeeds, and a planned leaf that exists is the
            // only conflict. Living after chromosome/phenotype resolution
            // keeps the refusal ahead of every compute and write. Only
            // meaningful when the root was actually scanned: a run that did
            // not look has no grounds to declare a conflict.
            if let (WriteMode::ErrorIfExists, Some(filter)) = (write_mode, existing_filter.as_ref())
            {
                let conflicts =
                    filter.existing_work(&sample_set_ids, &chromosomes, &resolved_phenotype_ids);
                if !conflicts.is_empty() {
                    log::error!(
                        "Cannot write: {} partition(s) already exist (error-if-exists mode)",
                        conflicts.len()
                    );
                    for key in conflicts.iter().take(3) {
                        log::error!("  - {}", key);
                    }
                    if conflicts.len() > 3 {
                        log::error!("  ... and {} more", conflicts.len() - 3);
                    }
                    return Err(format!(
                        "Partitions already exist (error-if-exists mode). {} conflicting partition(s) found.",
                        conflicts.len()
                    ).into());
                }
            }

            // LOCO reads are restricted to the chromosomes the analysis can
            // actually see: a chromosome-subsetted roar dataset must
            // not read offsets for chromosomes the runner will never
            // process. The scope is read-only metadata, derived once here so
            // every conditioning round resolves a byte-identical scope —
            // and therefore a byte-identical LOCO cache key. An explicit
            // request is already resolved against the dataset, so the scope
            // is that list. An empty request takes the dataset's chromosomes.
            let loco_load_scope = crate::loco_offset_repo::resolve_loco_load_scope(
                target_chromosomes.as_slice(),
                dataset_chromosomes,
            );

            // Overwrite replaces the partitions this run will write. The
            // repository always merge-compacts, so the directories have to be
            // gone before it exists. A chromosome omitted from this run is not
            // in `chromosomes` and is not deleted. `metadata/` is not a
            // partition directory.
            if write_mode == WriteMode::Overwrite {
                replace_planned_gwas_partitions(
                    final_storage.as_ref(),
                    &config.output_path,
                    &partition_columns,
                    &sample_set_ids,
                    &chromosomes,
                    &resolved_phenotype_ids,
                )?;
            }

            // A run that did not scan gets no skip manifest: `None` from
            // `preflight_existing_partitions` must not be laundered into a
            // filter over an empty set, which `compute_skip_manifest` would
            // read as "no partition exists" — an answer this run never
            // obtained.
            let work_manifest = existing_filter.as_ref().and_then(|filter| {
                empiroar_storage::compute_skip_manifest(
                    write_mode,
                    filter,
                    &sample_set_ids,
                    &chromosomes,
                    &resolved_phenotype_ids,
                )
            });

            // The ALL_PARTITIONS_EXIST short-circuit only applies to the
            // persisted-output path: it skips work whose partitions already
            // exist on disk. The in-memory capture path (conditional analysis)
            // does not write partitions and must never short-circuit here, or the
            // caller would silently receive empty round results via
            // `unwrap_or_default()`. That path yields `work_manifest == None`
            // because it never scanned, so this arm is unreachable for it; the
            // guard stays as the explicit statement of the invariant.
            // Before the scan: a resume decides which inline meta
            // partitions it replays from the GWAS output, and refuses what
            // it cannot replay.
            let meta_resume = match meta {
                Some(plan) if !config.return_results_in_memory => {
                    super::meta_resume::MetaResume::plan(
                        plan,
                        &config,
                        write_mode,
                        work_manifest.as_ref(),
                        &final_storage,
                        &sample_set_ids,
                        &super::execute::planned_inline_meta_partitions(
                            &resolved_phenotype_ids,
                            &chromosomes,
                        ),
                    )?
                }
                _ => None,
            };
            if !config.return_results_in_memory
                && work_manifest
                    .as_ref()
                    .is_some_and(|manifest| manifest.is_empty())
            {
                info!("{}", empiroar_storage::ALL_PARTITIONS_EXIST_LOG);
                return Ok(Prepared::Complete(meta_resume));
            }

            Ok::<_, Box<dyn Error>>((
                work_manifest,
                chromosomes,
                loco_load_scope,
                resolved_phenotype_ids.clone(),
                meta_resume,
            ))
        })?;

    if config.consistent_test_type_across_sample_sets && !config.runs_firth() {
        warn!(
            "--consistent-test-type-across-sample-sets forces Firth, but --binary-correction {} \
             does not run Firth; no cross-ancestry Firth pass will run",
            config.binary_correction
        );
    }

    let sample_sets = cohort.sample_sets.or_try_open(|| {
        sample_set_configs
            .as_deref()
            .map(|configs| create_sample_sets_from_configs(configs, &inputs.sample_index))
            .transpose()
    })?;
    let analysis = empiroar_runtime::span_block!(
        "commands.execute_gwas_analysis.covariates_and_intersection",
        {
            let covariates = cohort
                .covariates
                .or_try_open(|| open_covariates(&config, &inputs.sample_ids))?;
            resolve_analysis_cohort(
                &config,
                session,
                &inputs.phenotype_repo,
                &resolved_phenotype_ids,
                &inputs.sample_ids,
                &inputs.sample_index,
                sample_sets.as_deref(),
                covariates,
            )
        }
    )?;
    let AnalysisCohort {
        covariates,
        intersection,
    } = analysis;
    let OpenedInputs {
        genotype_repo,
        loco_offsets,
        sample_ids,
        sample_index: _,
        dataset_coding,
        dataset_chromosomes,
        target_chromosomes,
        phenotype_repo,
        phenotype_plan: _,
    } = inputs;
    let phenotype_repo = Box::new(phenotype_repo);
    info!(
        "Phenotype availability over {} phenotypes; phenotype scans opened: {}, kept across loads: {} MiB (estimated)",
        resolved_phenotype_ids.len(),
        phenotype_repo.scans_opened(),
        phenotype_repo.kept_scan_bytes() >> 20
    );

    let mut streaming_runner =
        empiroar_runtime::span_block!("commands.execute_gwas_analysis.build_streaming_runner", {
            let policy = ProcessorPolicy::from_config(&config);
            let processor_config = VectorizedBatchConfig {
                batch_size: config.block_size,
                fisher: policy.fisher,
                enable_firth_fallback: config.runs_firth(),
                firth_pvalue_threshold: config.firth_threshold,
                firth_sparse_mac_threshold: config.firth_sparse_mac_threshold,
                concurrent_batches: config.num_threads,
                consistent_test_type_across_sample_sets: config
                    .consistent_test_type_across_sample_sets,
                consistent_test_type_mcc_threshold: config.consistent_test_type_mcc_threshold,
                consistent_test_type_mac_threshold: config.consistent_test_type_mac_threshold,
                consistent_test_type_p_threshold: config.consistent_test_type_p_threshold,
                consistent_test_type_trigger_mcc: policy.consistent_test_type_trigger_mcc,
                min_qt_samples: policy.min_qt_samples,
                fe_score_row_mode: policy.fe_score_row_mode,
                spa_enabled: config.runs_spa(),
                covariate_preflight_auto_remediate: config.covariate_preflight_auto_remediate,
                spa_z_threshold: config.spa_z_threshold,
                spa_pthresh: config.spa_pthresh,
                min_effective_mac_filter: config.min_effective_mac_filter,
                max_effective_mac_filter: config.max_effective_mac_filter,
                common_carrier_threshold: config.common_carrier_threshold,
                missing_loco_offsets:
                    crate::loco_offset_repo::MissingLocoOffsets::from_allow_missing(
                        config.allow_missing_loco_offsets,
                    ),
            };

            Ok::<_, Box<dyn Error>>(
                StreamingGwasRunner::new(
                    genotype_repo,
                    phenotype_repo,
                    sample_ids.clone(),
                    processor_config,
                    dataset_coding,
                )?
                .with_phenotype_ids(resolved_phenotype_ids.clone())
                .with_prefetch_depth(config.prefetch_depth)
                .with_prefetch_read_concurrency(config.prefetch_read_concurrency)
                .with_phenotype_batch_size(width)
                .with_case_count_gate(config.case_count_gate.clone()),
            )
        })?;

    let (found_covariates, dropped_covariates, covariate_missingness) = match covariates {
        Some(resolved) => {
            let cov_repo: Box<dyn CovariateRepository> = Box::new(resolved.repository);
            streaming_runner = streaming_runner
                .with_covariate_repository(cov_repo)
                .with_sample_id_column(config.sample_id_column.clone())
                .with_complete_covariate_mask(resolved.complete_mask);
            (resolved.found, resolved.dropped, Some(resolved.missingness))
        }
        None => {
            let cov_repo: Box<dyn CovariateRepository> = Box::new(
                empiroar_repos::covariate_repo::NullCovariateRepository::new(
                    sample_ids.clone(),
                    &config.sample_id_column,
                ),
            );
            streaming_runner = streaming_runner.with_covariate_repository(cov_repo);
            (vec!["intercept".to_string()], Vec::new(), None)
        }
    };

    // Stepwise conditional analysis: wrap the covariate repository so each
    // conditioning lead's dosage is appended as an extra design matrix
    // column. Empty for standard runs, leaving the repo intact.
    if !config.conditioning_covariates.is_empty() {
        let inner = streaming_runner
            .take_covariate_repository()
            .expect("covariate repository set above");
        let wrapped: Box<dyn CovariateRepository> =
            Box::new(crate::conditional::ConditioningCovariateRepository::new(
                inner,
                sample_ids.clone(),
                config.sample_id_column.clone(),
                config.conditioning_covariates.clone(),
            ));
        streaming_runner = streaming_runner.with_covariate_repository(wrapped);
        info!(
            "Conditioning on {} lead variant(s) as covariates",
            config.conditioning_covariates.len()
        );
    }

    let configured =
        empiroar_runtime::span_block!("commands.execute_gwas_analysis.configure_gwas_pipeline", {
            let loco = LocoAttachment {
                configured: config.loco_root_config.is_configured(),
                offsets: &loco_offsets,
                scope: &loco_load_scope,
                case_count_gate: &config.case_count_gate,
                intersection: &intersection,
                phenotype_ids: &resolved_phenotype_ids,
                sample_ids: &sample_ids,
            };
            let (
                mut sample_set_inputs,
                variant_ids_to_load,
                sample_set_qc_metadata,
                variant_list_sources,
                regional_analyses,
                global_variant_id_count,
            ): (
                Vec<crate::metadata::SampleSetInput>,
                Option<empiroar_identity::variant_utils::Allowlist>,
                Vec<crate::metadata::SampleSetVariantQcMetadata>,
                Vec<empiroar_identity::variant_source::VariantListSourceProvenance>,
                Vec<empiroar_identity::variant_utils::RegionalInterval>,
                Option<usize>,
            ) = if let Some((final_configs, sample_sets)) =
                sample_set_configs.as_deref().zip(sample_sets)
            {
                info!("Multi-ancestry analysis mode: Configuring sample sets");
                let sample_set_roots = cohort
                    .loco_roots
                    .or_open(|| loco_roots(&config, Some(final_configs)));
                streaming_runner =
                    loco.attach(streaming_runner, &sample_set_roots, &sample_sets)?;

                let mut allowlists = empiroar_identity::variant_utils::SampleSetAllowlists::new(
                    &dataset_chromosomes,
                    target_chromosomes.as_slice(),
                    Some("--target-chromosomes"),
                );
                let global_selection = load_global_variant_list(&config, &mut allowlists)?;
                let global_variant_id_set = global_selection
                    .as_ref()
                    .and_then(|selection| selection.allowlist.clone());
                let mut can_restrict_loading = true;
                let mut loading_allowlists: Vec<empiroar_identity::variant_utils::Allowlist> =
                    Vec::new();
                let mut variant_list_sources = Vec::new();

                let mut qc_policies: Vec<crate::variant_qc_filter::SampleSetVariantQcPolicy> =
                    Vec::with_capacity(final_configs.len());
                let mut sample_set_qc_metadata: Vec<crate::metadata::SampleSetVariantQcMetadata> =
                    Vec::with_capacity(final_configs.len());
                for sc in final_configs {
                    let resolved = config
                        .variant_qc_cli_policy
                        .resolve(&sc.sample_set_id, sc.variant_qc.as_ref());
                    let (variant_list_filter_source, effective_allowlist) = load_qc_allowlist(
                        resolved.variant_list_filter.as_deref(),
                        &sc.sample_set_id,
                        config.variant_list.as_deref(),
                        global_selection.as_ref(),
                        &mut allowlists,
                    )?;
                    if let Some(allowlist) = effective_allowlist.as_ref() {
                        variant_list_sources.push(allowlist.provenance.clone());
                    }

                    // A per-set QC list replaces the global list. They are not
                    // intersected. The scan union is what loading will see.
                    let loading_allowlist = effective_allowlist
                        .as_ref()
                        .map(|list| list.ids.clone())
                        .or_else(|| global_variant_id_set.clone());
                    if let Some(allowlist) = loading_allowlist {
                        loading_allowlists.push(allowlist);
                    } else {
                        can_restrict_loading = false;
                    }

                    if !resolved.is_empty() {
                        sample_set_qc_metadata.push(
                            crate::metadata::SampleSetVariantQcMetadata::from_resolved_thresholds(
                                sc.sample_set_id.clone(),
                                &resolved,
                                variant_list_filter_source,
                                effective_allowlist
                                    .as_ref()
                                    .map(|list| list.ids.len() as u64),
                            ),
                        );
                    }

                    qc_policies.push(crate::variant_qc_filter::SampleSetVariantQcPolicy {
                        sample_set_id: sc.sample_set_id.clone(),
                        thresholds: resolved,
                        variant_id_allowlist: effective_allowlist
                            .as_ref()
                            .map(|list| list.ids.clone()),
                    });
                }
                let qc_filter =
                    crate::variant_qc_filter::SampleSetVariantQcFilter::new(qc_policies);
                if qc_filter.is_active() {
                    info!("Variant QC filter active for multi-ancestry GWAS run");
                    streaming_runner = streaming_runner.with_variant_qc_filter(qc_filter);
                }
                let variant_ids_to_load = if can_restrict_loading {
                    union_allowlists(&loading_allowlists)
                } else {
                    None
                };

                let specs: Vec<crate::metadata::SampleSetInputSpec> = final_configs
                    .iter()
                    .zip(sample_set_roots.iter())
                    .map(
                        |(sc, (_id, resolved_root))| crate::metadata::SampleSetInputSpec {
                            source_path: sc.sample_set_ids.clone(),
                            loco_root_resolved_path: resolved_root.clone(),
                            output_partition_root: {
                                // sample_set_id is validated at the config
                                // boundary (run.rs sample-set resolution), so
                                // segment building cannot fail for real records.
                                let segment =
                                    empiroar_storage::partition_encoding::build_partition_segment(
                                        "sample_set_id",
                                        &sc.sample_set_id,
                                    )
                                    .expect("sample_set_id validated at config boundary");
                                format!("{}/{}", config.output_path, segment)
                            },
                            file_sample_count: sc
                                .parsed_sample_ids
                                .as_ref()
                                .map(|ids| ids.len())
                                .or_else(|| {
                                    read_sample_ids_from_file(&sc.sample_set_ids)
                                        .map(|ids| ids.len())
                                        .ok()
                                }),
                        },
                    )
                    .collect();

                let inputs = crate::metadata::build_multi_ancestry_inputs(
                    &sample_sets,
                    &specs,
                    &intersection,
                );
                streaming_runner = streaming_runner.with_sample_sets(sample_sets);
                info!("Multi-ancestry sample sets configured successfully");
                (
                    inputs,
                    variant_ids_to_load,
                    sample_set_qc_metadata,
                    variant_list_sources,
                    global_selection
                        .as_ref()
                        .map(|selection| selection.regional_intervals.clone())
                        .unwrap_or_default(),
                    global_selection.as_ref().map(|selection| {
                        selection
                            .allowlist
                            .as_ref()
                            .map(|ids| ids.len())
                            .unwrap_or(0)
                    }),
                )
            } else {
                let sample_set_roots = cohort.loco_roots.or_open(|| loco_roots(&config, None));
                let loco_root_resolved_path =
                    sample_set_roots.first().and_then(|(_, root)| root.clone());
                // A non-LOCO implicit run keeps the runner's own per-slice
                // case-count gate.
                if loco.uses_loco(&sample_set_roots) {
                    let all_samples = [SampleSet::all_samples(
                        sample_ids.len() as u32,
                        "all_samples".to_string(),
                    )];
                    streaming_runner =
                        loco.attach(streaming_runner, &sample_set_roots, &all_samples)?;
                }
                let resolved = config.variant_qc_cli_policy.resolve("all_samples", None);
                let mut allowlists = empiroar_identity::variant_utils::SampleSetAllowlists::new(
                    &dataset_chromosomes,
                    target_chromosomes.as_slice(),
                    Some("--target-chromosomes"),
                );
                let global_selection = load_global_variant_list(&config, &mut allowlists)?;
                let mut variant_ids_to_load = global_selection
                    .as_ref()
                    .and_then(|selection| selection.allowlist.clone());
                let (variant_list_filter_source, effective_allowlist) = load_qc_allowlist(
                    resolved.variant_list_filter.as_deref(),
                    "all_samples",
                    config.variant_list.as_deref(),
                    global_selection.as_ref(),
                    &mut allowlists,
                )?;
                let mut variant_list_sources = Vec::new();
                if let Some(allowlist) = effective_allowlist.as_ref() {
                    variant_list_sources.push(allowlist.provenance.clone());
                }
                let mut sample_set_qc_metadata = Vec::new();
                if !resolved.is_empty() {
                    sample_set_qc_metadata.push(
                        crate::metadata::SampleSetVariantQcMetadata::from_resolved_thresholds(
                            "all_samples".to_string(),
                            &resolved,
                            variant_list_filter_source,
                            effective_allowlist
                                .as_ref()
                                .map(|list| list.ids.len() as u64),
                        ),
                    );
                    let qc_filter = crate::variant_qc_filter::SampleSetVariantQcFilter::new(vec![
                        crate::variant_qc_filter::SampleSetVariantQcPolicy {
                            sample_set_id: "all_samples".to_string(),
                            thresholds: resolved,
                            variant_id_allowlist: effective_allowlist
                                .as_ref()
                                .map(|list| list.ids.clone()),
                        },
                    ]);
                    if qc_filter.is_active() {
                        info!("Variant QC filter active for default 'all_samples' run");
                        streaming_runner = streaming_runner.with_variant_qc_filter(qc_filter);
                    }
                }
                if let Some(allowlist) = effective_allowlist.as_ref() {
                    variant_ids_to_load = Some(allowlist.ids.clone());
                }
                let inputs = vec![crate::metadata::build_default_input(
                    sample_ids.len(),
                    &config.output_path,
                    loco_root_resolved_path,
                    &intersection,
                )];
                (
                    inputs,
                    variant_ids_to_load,
                    sample_set_qc_metadata,
                    variant_list_sources,
                    global_selection
                        .as_ref()
                        .map(|selection| selection.regional_intervals.clone())
                        .unwrap_or_default(),
                    global_selection.as_ref().map(|selection| {
                        selection
                            .allowlist
                            .as_ref()
                            .map(|ids| ids.len())
                            .unwrap_or(0)
                    }),
                )
            };
            for (input, missingness) in sample_set_inputs
                .iter_mut()
                .zip(covariate_missingness.into_iter().flatten())
            {
                input.covariate_missingness = Some(missingness);
            }

            if !target_chromosomes.is_all() {
                streaming_runner = streaming_runner
                    .with_target_chromosomes(target_chromosomes.as_slice().to_vec())?;
            }
            let regional_analyses =
                regional_analyses_for_run(&config.regional_analyses, regional_analyses);
            if !regional_analyses.is_empty() {
                info!(
                    "Regional analyses active from --variant-list: {} interval(s)",
                    regional_analyses.len()
                );
                streaming_runner = streaming_runner.with_regional_analyses(regional_analyses);
            }

            if let Some(ref trait_type_str) = config.trait_type {
                streaming_runner = streaming_runner.with_trait_type(trait_type_str.parse()?);
            }

            Ok::<_, Box<dyn Error>>((
                sample_set_inputs,
                variant_ids_to_load,
                streaming_runner,
                sample_set_qc_metadata,
                variant_list_sources,
                global_variant_id_count,
            ))
        })?;
    let (
        sample_set_inputs,
        variant_ids_to_load,
        streaming_runner,
        sample_set_qc_metadata,
        variant_list_sources,
        global_variant_id_count,
    ) = configured;

    Ok(Prepared::Run(Box::new(PreparedGwas {
        config,
        write_mode,
        streaming_runner,
        variant_ids_to_load,
        work_manifest,
        planned_chromosomes,
        planned_phenotype_ids,
        final_storage,
        found_covariates,
        dropped_covariates,
        intersection,
        sample_set_inputs,
        sample_set_qc_metadata,
        variant_list_sources,
        global_variant_id_count,
        meta_resume,
    })))
}

/// Resolved covariates the runner is configured with.
struct ResolvedCovariates {
    repository: ParquetCovariateRepository,
    found: Vec<String>,
    dropped: Vec<String>,
    missingness: Vec<CovariateMissingnessMetadata>,
    complete_mask: croaring::Bitmap,
}

/// The analysis cohort: its covariates, when configured, and its sample
/// intersection with each sample set's phenotype counts.
struct AnalysisCohort {
    covariates: Option<ResolvedCovariates>,
    intersection: SampleIntersectionResult,
}

/// Resolve covariates and the request-wide phenotype availability together.
///
/// The covariate scan runs first over every sample-set member, so the
/// availability stream can count each set over its complete-covariate
/// candidates. The policy then judges completeness over the analysis cohort
/// that the availability union leaves. No phenotype value outlives the
/// stream.
fn resolve_analysis_cohort(
    config: &GwasConfig,
    session: Option<&RunSession>,
    phenotype_repo: &dyn PhenotypeRepository,
    phenotype_ids: &[String],
    sample_ids: &[String],
    sample_index: &empiroar_identity::sample_utils::SampleIndex,
    sample_sets: Option<&[SampleSet]>,
    covariates: Option<OpenedCovariates>,
) -> Result<AnalysisCohort, Box<dyn Error>> {
    let genotype_count = sample_ids.len();
    let explicit_phenotype_type = config
        .trait_type
        .as_deref()
        .map(str::parse::<empiroar_repos::phenotype_repo::PhenotypeType>)
        .transpose()?;
    let stream_availability = |restriction: Option<&croaring::Bitmap>| {
        let scopes = match sample_sets {
            Some(sets) => sets
                .iter()
                .map(|set| CountScope::within(set.samples.clone(), restriction))
                .collect(),
            None => vec![CountScope::within(
                croaring::Bitmap::from_range(0..genotype_count as u32),
                restriction,
            )],
        };
        PhenotypeAvailability::stream(
            phenotype_repo,
            phenotype_ids,
            explicit_phenotype_type.as_ref(),
            genotype_count,
            scopes,
        )
    };

    let Some(OpenedCovariates {
        repository: cov_repo,
        found,
        missing,
    }) = covariates
    else {
        let availability = stream_availability(None)?;
        return Ok(AnalysisCohort {
            covariates: None,
            intersection: SampleIntersectionResult::from_availability(availability, None),
        });
    };
    if let Some(session) = session {
        super::reports::record_resolved_covariates(session, &found)?;
    }
    let sample_sets = sample_sets.unwrap_or_default();
    let candidates =
        CandidateCovariateCohort::scan(&cov_repo, &found, sample_ids, sample_sets, sample_index)?;
    let availability = stream_availability(Some(candidates.complete_mask()))?;
    let resolved = candidates.resolve(
        availability.union(),
        MissingCovariatePolicy::from_allow_missing(config.allow_missing_covariates),
    )?;
    let complete_mask = master_index_mask(resolved.cohort.sample_ids(), sample_index)?;
    let covariate_row_count = cov_repo.get_available_sample_ids()?.len();
    let intersection = SampleIntersectionResult::from_availability(
        availability,
        Some(CovariateIntersection::new(
            complete_mask.clone(),
            covariate_row_count,
        )),
    );
    Ok(AnalysisCohort {
        covariates: Some(ResolvedCovariates {
            repository: cov_repo,
            found,
            dropped: missing,
            missingness: resolved.missingness,
            complete_mask,
        }),
        intersection,
    })
}

/// Requested phenotypes no sample has a value for, from the streamed
/// availability's global counts.
fn unobserved_phenotypes(intersection: &SampleIntersectionResult) -> HashSet<&str> {
    intersection
        .global_intersection()
        .per_phenotype
        .iter()
        .filter(|counts| counts.non_null_count == 0)
        .map(|counts| counts.phenotype_id.as_str())
        .collect()
}

/// Each observed phenotype's trait type as the slice load tests it, from the
/// streamed availability's global counts.
fn loaded_trait_types(
    intersection: &SampleIntersectionResult,
) -> HashMap<&str, crate::loco_offset_repo::LocoTraitType> {
    use crate::loco_offset_repo::LocoTraitType;
    intersection
        .global_intersection()
        .per_phenotype
        .iter()
        .filter(|counts| counts.non_null_count > 0)
        .map(|counts| {
            let loaded = if counts.is_binary() {
                LocoTraitType::Binary
            } else {
                LocoTraitType::Quantitative
            };
            (counts.phenotype_id.as_str(), loaded)
        })
        .collect()
}

/// What installing a run's LOCO offsets on the runner reads.
struct LocoAttachment<'a> {
    /// `--loco-root` or an override was given, possibly only for sets
    /// outside this run, as in a batch step of one set.
    configured: bool,
    offsets: &'a crate::loco_offset_repo::LocoOffsetCache,
    scope: &'a crate::loco_offset_repo::LocoLoadScope,
    case_count_gate: &'a empiroar_core::phenotype::CaseCountGate,
    intersection: &'a SampleIntersectionResult,
    phenotype_ids: &'a [String],
    sample_ids: &'a [String],
}

impl LocoAttachment<'_> {
    /// A run uses LOCO when a set has a root or LOCO was configured at all;
    /// a set of a LOCO run without a root then has no offsets to score with.
    fn uses_loco(&self, roots: &[(String, Option<String>)]) -> bool {
        self.configured || roots.iter().any(|(_, root)| root.is_some())
    }

    /// Gate, open and type-check the offsets of `sample_sets` under their
    /// `roots`, and hand the source to the runner.
    fn attach(
        &self,
        mut streaming_runner: StreamingGwasRunner,
        roots: &[(String, Option<String>)],
        sample_sets: &[SampleSet],
    ) -> Result<StreamingGwasRunner, Box<dyn Error>> {
        // A binary pair below `--min-case-count` is removed from that
        // ancestry's offset search before the load. WGR applies the
        // same cutoff and wrote no partition, so a listed gated pair would be
        // a missing offset, which fails the run by default. The count is the
        // streamed availability's, over the ancestry's complete-covariate
        // samples: the same eligible set the runner uses once the processor
        // exists. Quantitative ids stay in every search list. A phenotype no
        // sample has a value for is in no search list either: WGR skipped it,
        // and the slice load reports it as missing input.
        let unobserved = unobserved_phenotypes(self.intersection);
        let pre_loco_skip = pre_loco_case_count_skip(
            self.case_count_gate,
            sample_sets,
            self.intersection,
            &unobserved,
        );
        let loco_search: Vec<(String, Option<String>, Vec<String>)> = roots
            .iter()
            .map(|(sample_set_id, root)| {
                let phenotypes = self
                    .phenotype_ids
                    .iter()
                    .filter(|phenotype_id| {
                        !unobserved.contains(phenotype_id.as_str())
                            && !pre_loco_skip.contains(sample_set_id, phenotype_id)
                    })
                    .cloned()
                    .collect();
                (sample_set_id.clone(), root.clone(), phenotypes)
            })
            .collect();
        let requested_binary_ids: Vec<String> = self
            .intersection
            .global_intersection()
            .per_phenotype
            .iter()
            .filter(|counts| {
                counts.is_binary() && !unobserved.contains(counts.phenotype_id.as_str())
            })
            .map(|counts| counts.phenotype_id.clone())
            .collect();
        let gated_sample_sets = pre_loco_skip.fully_gated_sample_sets(&requested_binary_ids);
        for note in &gated_sample_sets {
            info!(
                "Skipping LOCO offset load for sample set '{}': every requested binary phenotype was gated ({} pair(s))",
                note.sample_set_id, note.n_pairs
            );
        }
        streaming_runner.merge_case_count_skip_set(pre_loco_skip);
        streaming_runner.set_gated_sample_sets(gated_sample_sets);

        // The open lists only the resolved effective scope's chromosomes, not
        // the raw request, and the scope's provenance is logged
        // separately from the requested configuration the parameter report
        // records. A known-empty scope opens nothing.
        //
        // The open lists each set's root and counts its coverage, which reads
        // every listed partition once and keeps only the counts. Each
        // chromosome's scope then reads the slice's surviving pairs on that
        // chromosome. The open goes through the caller's cache: a conditional
        // round loop hands every round the same cache, and the scope comes
        // from the dataset metadata so every round derives the same key, so
        // listing and counting happen once per run.
        if !self.uses_loco(roots) {
            return Ok(streaming_runner);
        }
        log_loco_scope(roots, self.scope);
        let Some(loco_chromosomes) = self.scope.loader_chromosomes() else {
            return Ok(streaming_runner);
        };
        let ancestries: Vec<(&str, &croaring::Bitmap)> = sample_sets
            .iter()
            .map(|set| (set.sample_set_id.as_str(), &set.samples))
            .collect();
        let source = self.offsets.open_source(
            &loco_search,
            loco_chromosomes,
            self.sample_ids,
            &ancestries,
        )?;
        // Checked before the first slice, so a mismatch in any slice's
        // phenotype writes no partition.
        source.check_trait_types(&loco_search, &loaded_trait_types(self.intersection))?;
        Ok(streaming_runner.with_loco_source(source))
    }
}

/// The pre-LOCO case-count gate over each sample set's streamed case and
/// control counts. A quantitative phenotype has no case count and is never
/// gated, and neither is an `unobserved` one: the slice load reports it as
/// missing input.
fn pre_loco_case_count_skip(
    gate: &empiroar_core::phenotype::CaseCountGate,
    sample_sets: &[SampleSet],
    intersection: &SampleIntersectionResult,
    unobserved: &HashSet<&str>,
) -> crate::case_count_gate::CaseCountSkipSet {
    let counts = sample_sets.iter().flat_map(|sample_set| {
        let (_, phenotypes) = intersection.compute_sample_set_counts(&sample_set.samples);
        phenotypes.into_iter().filter_map(move |counts| {
            if unobserved.contains(counts.phenotype_id.as_str()) {
                return None;
            }
            Some((
                sample_set.sample_set_id.clone(),
                counts.phenotype_id,
                counts.n_cases? as u32,
                counts.n_controls? as u32,
            ))
        })
    });
    crate::case_count_gate::gate_counted_pairs(gate, counts)
}

/// Intervals the runner should apply.
///
/// A non-empty `configured` list is the round's own region. It replaces
/// intervals parsed from `--variant-list`. The CLI leaves `configured`
/// empty, so a plain run uses the list.
pub(crate) fn regional_analyses_for_run(
    configured: &[empiroar_identity::variant_utils::RegionalInterval],
    from_variant_list: Vec<empiroar_identity::variant_utils::RegionalInterval>,
) -> Vec<empiroar_identity::variant_utils::RegionalInterval> {
    if configured.is_empty() {
        from_variant_list
    } else {
        configured.to_vec()
    }
}

/// Resolve the raw `--variant-list` once for the implicit cohort.
///
/// Ids become the shared [`Allowlist`]. Regional intervals are split from
/// that same ordered view, so a pure interval is not refused and a file is
/// not read again by a later QC load of the same source.
fn load_global_variant_list(
    config: &GwasConfig,
    allowlists: &mut empiroar_identity::variant_utils::SampleSetAllowlists<'_>,
) -> Result<Option<empiroar_identity::variant_utils::VariantListSelection>, Box<dyn Error>> {
    let Some(source) = config.variant_list.as_deref() else {
        return Ok(None);
    };
    if source.trim().is_empty() {
        return Ok(None);
    }
    allowlists
        .load_selection(
            source,
            &empiroar_identity::variant_source::SampleSetBinding::Cohort,
            "--variant-list",
        )
        .map(Some)
}

/// Union the allowlists a multi-set scan must load.
///
/// Every set the same `Arc` returns that `Arc`: no second table. Different
/// lists insert the source `Arc<str>` elements into one new set. An empty
/// slice is no restriction.
pub(crate) fn union_allowlists(
    sets: &[empiroar_identity::variant_utils::Allowlist],
) -> Option<empiroar_identity::variant_utils::Allowlist> {
    let Some(first) = sets.first() else {
        return None;
    };
    if sets.iter().all(|ids| ids.ptr_eq(first)) {
        return Some(first.clone());
    }
    let mut union = ahash::AHashSet::with_capacity(sets.iter().map(|ids| ids.len()).sum());
    for ids in sets {
        for id in ids.iter() {
            union.insert(Arc::clone(id));
        }
    }
    empiroar_identity::variant_utils::Allowlist::from_set(union, "--variant-list", "union").ok()
}

/// Load one sample set's QC allowlist and its source marker.
///
/// The global `--variant-list` is already the QC policy's fallback. When
/// this source is that argument, the allowlist is the selection already
/// resolved: a later `load` of an interval or mixed list would refuse the
/// interval, and a second resolver would read a prune root again. A
/// different source (a per-set override) loads through the same
/// `SampleSetAllowlists`, so a shared path still hits that cache.
fn load_qc_allowlist(
    source: Option<&str>,
    sample_set_id: &str,
    global_source: Option<&str>,
    global_selection: Option<&empiroar_identity::variant_utils::VariantListSelection>,
    allowlists: &mut empiroar_identity::variant_utils::SampleSetAllowlists<'_>,
) -> Result<
    (
        Option<String>,
        Option<empiroar_identity::variant_utils::SampleSetAllowlist>,
    ),
    Box<dyn Error>,
> {
    let Some(source) = source.filter(|value| !value.trim().is_empty()) else {
        return Ok((None, None));
    };
    let marker = empiroar_identity::variant_utils::variant_list_filter_source_marker(source)?;
    if global_source.is_some_and(|global| global == source) {
        let Some(selection) = global_selection else {
            return Ok((Some(marker), None));
        };
        let Some(ids) = selection.allowlist.clone() else {
            // Interval-only: selection, not an id allowlist.
            return Ok((Some(marker), None));
        };
        return Ok((
            Some(marker),
            Some(empiroar_identity::variant_utils::SampleSetAllowlist {
                ids,
                provenance: selection
                    .provenance
                    .clone()
                    .for_analysis_sample_set(sample_set_id.to_string()),
            }),
        ));
    }
    // A different source is a per-set override. The error must name that flag.
    let allowlist = allowlists.load(
        source,
        &empiroar_identity::variant_source::SampleSetBinding::SampleSet(sample_set_id.to_string()),
        "--variant-list-override",
    )?;
    Ok((Some(marker), Some(allowlist)))
}

#[cfg(test)]
mod regional_precedence_tests {
    use super::regional_analyses_for_run;
    use empiroar_identity::variant_utils::RegionalInterval;

    fn interval(chromosome: &str, start_pos: u32, end_pos: u32) -> RegionalInterval {
        RegionalInterval {
            chromosome: chromosome.to_string(),
            start_pos,
            end_pos,
        }
    }

    /// A conditional round sets `regional_analyses` to its own region after
    /// the base config has stored `--variant-list`. That region wins.
    #[test]
    fn configured_region_replaces_intervals_from_the_variant_list() {
        let from_list = vec![interval("chr1", 100, 200)];
        let round = vec![interval("chr2", 1, 50)];
        let applied = regional_analyses_for_run(&round, from_list);
        assert_eq!(applied.len(), 1);
        assert_eq!(applied[0].chromosome, "chr2");
        assert_eq!(applied[0].start_pos, 1);
        assert_eq!(applied[0].end_pos, 50);
    }

    /// The CLI leaves `regional_analyses` empty. Intervals parsed from
    /// `--variant-list` are what the runner applies, including a mixed list.
    #[test]
    fn empty_configured_region_uses_the_variant_list_intervals() {
        let from_list = vec![interval("chr1", 100, 200), interval("chr3", 5, 9)];
        let applied = regional_analyses_for_run(&[], from_list);
        assert_eq!(applied.len(), 2);
        assert_eq!(applied[0].start_pos, 100);
        assert_eq!(applied[1].chromosome, "chr3");
    }
}

#[cfg(test)]
mod allowlist_union_tests {
    use super::union_allowlists;
    use empiroar_identity::variant_source::SampleSetBinding;
    use empiroar_identity::variant_utils::SampleSetAllowlists;
    use std::sync::Arc;

    fn allowlist(source: &str) -> empiroar_identity::variant_utils::Allowlist {
        SampleSetAllowlists::new(&[], &[], None)
            .load(source, &SampleSetBinding::Cohort, "--variant-list")
            .expect("ids")
            .ids
    }

    #[test]
    fn same_arc_union_is_that_arc() {
        let ids = allowlist("chr1:1:A:T,chr1:2:G:C");
        let union = union_allowlists(&[ids.clone(), ids.clone()]).expect("union");
        assert!(union.ptr_eq(&ids));
        assert_eq!(union.len(), 2);
    }

    #[test]
    fn different_lists_share_source_arcs() {
        let left = allowlist("chr1:1:A:T,chr1:2:G:C");
        let right = allowlist("chr1:2:G:C,chr2:3:A:C");
        let union = union_allowlists(&[left.clone(), right.clone()]).expect("union");
        assert!(!union.ptr_eq(&left));
        assert_eq!(union.len(), 3);
        let shared = left.iter().next().expect("id");
        let in_union = union
            .iter()
            .find(|id| id.as_ref() == shared.as_ref())
            .expect("element");
        assert!(
            Arc::ptr_eq(shared, in_union),
            "union inserts the source Arc<str>, not a new String"
        );
    }

    /// A per-set list replaces the global list. The union is the per-set
    /// Arc, not the intersection and not a copy of the global ids.
    #[test]
    fn per_set_list_replaces_the_global_list() {
        let global = allowlist("chr1:1:A:T,chr1:9:G:T");
        let per_set = allowlist("chr2:4:A:C");
        let replaced = per_set.clone();
        assert!(!replaced.ptr_eq(&global));
        let union = union_allowlists(std::slice::from_ref(&replaced)).expect("one set");
        assert!(union.ptr_eq(&per_set));
        assert!(!union.contains("chr1:1:A:T"));
        assert!(union.contains("chr2:4:A:C"));
    }
}

#[cfg(test)]
mod pre_loco_gate_tests {
    use super::pre_loco_case_count_skip;
    use croaring::Bitmap;
    use empiroar_core::phenotype::CaseCountGate;
    use empiroar_identity::sample_utils::SampleSet;
    use empiroar_repos::sample_intersection::{
        PhenotypeNonNullInfo, SampleIntersectionBuilder, SampleIntersectionResult,
    };
    use std::collections::HashSet;

    /// Ten samples; sample 2 has incomplete covariates. `rare` has one case
    /// in `AFR` (sample 2) and two in `EUR`; `qt` is quantitative.
    fn intersection() -> SampleIntersectionResult {
        let mut builder = SampleIntersectionBuilder::new(10);
        builder.add_phenotype(PhenotypeNonNullInfo::from_binary(
            "rare",
            10,
            &Bitmap::new(),
            &Bitmap::of(&[2, 6, 7]),
        ));
        builder.add_phenotype(PhenotypeNonNullInfo::from_quantitative("qt", &[false; 10]));
        let mut complete = Bitmap::from_range(0..10);
        complete.remove(2);
        builder.set_covariate_bitmap(complete, 9);
        builder.build()
    }

    fn sample_sets() -> [SampleSet; 2] {
        [
            SampleSet::from_indices(&[0, 1, 2, 3, 4], "AFR".to_string()),
            SampleSet::from_indices(&[5, 6, 7, 8, 9], "EUR".to_string()),
        ]
    }

    /// The count is over complete-covariate samples, so the covariate drop
    /// removes AFR's only case. EUR keeps two and passes; `qt` has no case
    /// count and is never gated.
    #[test]
    fn counts_cases_over_complete_covariate_samples_and_skips_quantitative() {
        let intersection = intersection();
        let skip = pre_loco_case_count_skip(
            &CaseCountGate::from_pairs(Some(1), []),
            &sample_sets(),
            &intersection,
            &HashSet::new(),
        );
        assert!(skip.contains("AFR", "rare"));
        assert!(!skip.contains("EUR", "rare"));
        assert!(!skip.contains("AFR", "qt"));
        assert_eq!(skip.fully_gated_sample_sets(&["rare".to_string()]).len(), 1);
    }

    /// An unobserved phenotype is never gated, whatever its counts.
    #[test]
    fn an_unobserved_phenotype_is_not_gated() {
        let intersection = intersection();
        let skip = pre_loco_case_count_skip(
            &CaseCountGate::from_pairs(Some(1), []),
            &sample_sets(),
            &intersection,
            &HashSet::from(["rare"]),
        );
        assert!(!skip.contains("AFR", "rare"));
    }

    #[test]
    fn an_inactive_gate_skips_nothing() {
        let intersection = intersection();
        let skip = pre_loco_case_count_skip(
            &CaseCountGate::default(),
            &sample_sets(),
            &intersection,
            &HashSet::new(),
        );
        assert!(!skip.contains("AFR", "rare"));
    }
}

#[cfg(test)]
mod processor_policy_tests {
    use super::ProcessorPolicy;
    use crate::test_support::minimal_gwas_config;
    use crate::vectorized_batch_processor::{FisherDecision, FisherHeadline, FisherOpportunity};
    use crate::FeScoreRowMode;
    use empiroar_core::phenotype::QuantitativeSampleFloor;

    /// Every projected field gets its own sentinel, none equal to a default,
    /// so a swapped or dropped field fails.
    #[test]
    fn every_projected_field_reads_its_own_config_field() {
        for mode in [FeScoreRowMode::Off, FeScoreRowMode::Always] {
            let mut config = minimal_gwas_config("/out");
            config.min_cell_count_threshold = 7;
            config.consistent_test_type_trigger_mcc = 16;
            config.fet_max_mac = 11;
            config.fet_max_emcc = 12.5;
            config.fe_score_row_mode = mode;
            config.quantitative_sample_floor =
                QuantitativeSampleFloor::try_from_flag(15).expect("floor");

            let policy = ProcessorPolicy::from_config(&config);

            assert_eq!(policy.fisher.sparse_ceilings_for_test(), (11, 12.5));
            assert_eq!(policy.fe_score_row_mode, mode);
            assert_eq!(
                policy
                    .fisher
                    .decide(FisherOpportunity::LowCalledCell { min_cell_count: 6 }),
                FisherDecision::Emit {
                    reason: None,
                    route: crate::entities::FisherRoute::CalledCell,
                }
            );
            assert_eq!(
                policy
                    .fisher
                    .decide(FisherOpportunity::LowCalledCell { min_cell_count: 7 }),
                FisherDecision::Decline
            );
            assert_eq!(policy.consistent_test_type_trigger_mcc, 16);
            assert_eq!(policy.min_qt_samples, 15);
            assert_eq!(
                policy.fisher,
                FisherHeadline::default()
                    .with_min_cell_count(7)
                    .with_sparse_fallback(11, 12.5)
            );
        }
    }
}
