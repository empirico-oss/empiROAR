//! WGR orchestration: config types and `run_wgr` entry point.

use std::collections::{BTreeSet, HashSet};
use std::error::Error;
use std::sync::Arc;
use std::time::Duration;

use log::{info, warn};

use croaring::Bitmap;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_identity::sample_utils::SampleIndex;
use empiroar_repos::covariate_repo::{
    CompleteCovariateCohort, CovariateMissingnessMetadata, CovariateRepository, CovariateUniverse,
    MissingCovariatePolicy, ParquetCovariateRepository,
};
use empiroar_repos::phenotype_repo::{
    ParquetWidePhenotypeRepo, PhenotypeRepository, PhenotypeType,
};
use empiroar_repos::sample_intersection::{
    GlobalSampleIntersection, SampleIntersectionBuilder, SampleIntersectionResult,
};
use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_runtime::resource_profile::{
    write_resource_profile_timeseries, ResourceProfileConfig, ResourceProfileSession,
};
use empiroar_runtime::run_metadata::{RunAnnotations, RunReport, RunSession};
use empiroar_storage::{WriteMode, WriteModeSupport};

use crate::cohort::{CohortVariantFilter, WgrCohort, WgrCohortPlan, WgrCohortPlanRequest};
use crate::entities::GramStrategy;
use crate::entities::Level0Schedule;
use crate::entities::WgrConfig;
use crate::entities::WgrExportContext;
use crate::entities::{WgrRunMetadata, WgrVariantQcMetadata};
use crate::metadata::WGR_RUN;
use crate::runner::DefaultWgrRunner;
use crate::target_chromosomes::TargetChromosomes;
use crate::traits::CohortExportRecord;
use crate::traits::{LocoExportOptions, LocoExporter};
use empiroar_core::phenotype::CaseCountGate;

#[derive(Debug, Clone)]
pub struct SimpleWgrConfig {
    pub genetic_data_path: String,
    pub phenotype_data_path: String,
    pub covariate_data_path: String,
    pub output_path: String,
    pub num_threads: usize,
    pub target_phenotypes: Vec<String>,
    pub chromosomes: Vec<String>,
    pub block_size: usize,
    /// Block-decode prefetch queue depth. `0` auto, `1` par_iter, `>= 2` scanner.
    pub prefetch_depth: usize,
    pub phenotype_batch_size: Option<std::num::NonZeroUsize>,
    pub enable_level0_caching: bool,
    pub level0_cache_dir: Option<String>,
    pub force_recompute_level0: bool,
    pub trait_type: Option<String>,
    pub sample_set_id: String,
    pub sample_set_config: Option<String>,
    pub sample_sets: Vec<String>,
    /// Run-wide variant id list from `--variants`. None if unset.
    pub variants: Option<String>,
    pub variant_qc: empiroar_variant_ops::VariantQcCliPolicy,
    pub covariate_list: Option<Vec<String>>,
    /// Allow samples with a missing covariate row or a non-finite used covariate
    /// value to be dropped from the analysis cohort. Default false: error if any
    /// sample in the sample set is incomplete on the used covariates.
    pub allow_missing_covariates: bool,
    pub write_mode: WriteMode,
    pub annotations: RunAnnotations,
    pub gram_strategy: GramStrategy,
    pub emit_fold_assignments: bool,
    pub load_fold_assignments_path: Option<String>,
    pub resource_profile_enabled: bool,
    pub resource_profile_interval_seconds: f64,
    pub resource_profile_output_timeseries: Option<String>,
    pub sample_id_column: String,
    /// Level 0 retention schedule. Default is in-memory. `--low-mem` spills
    /// each trait's Level 0 blocks and keeps one dense genotype block live.
    pub level0_schedule: Level0Schedule,
    /// Quantitative complete-sample floor. Omitted flag is 3.
    pub quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor,
}

impl Default for SimpleWgrConfig {
    fn default() -> Self {
        Self {
            genetic_data_path: String::new(),
            phenotype_data_path: String::new(),
            covariate_data_path: String::new(),
            output_path: String::new(),
            num_threads: 1,
            target_phenotypes: Vec::new(),
            chromosomes: Vec::new(),
            block_size: 1000,
            prefetch_depth: 0,
            phenotype_batch_size: None,
            enable_level0_caching: false,
            level0_cache_dir: None,
            force_recompute_level0: false,
            trait_type: None,
            sample_set_id: String::new(),
            sample_set_config: None,
            sample_sets: Vec::new(),
            variants: None,
            variant_qc: empiroar_variant_ops::VariantQcCliPolicy::default(),
            covariate_list: None,
            allow_missing_covariates: false,
            write_mode: empiroar_storage::WriteMode::default(),
            annotations: empiroar_runtime::run_metadata::RunAnnotations::default(),
            gram_strategy: crate::entities::GramStrategy::default(),
            emit_fold_assignments: false,
            load_fold_assignments_path: None,
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 10.0,
            resource_profile_output_timeseries: None,
            sample_id_column: String::new(),
            level0_schedule: crate::entities::Level0Schedule::default(),
            quantitative_sample_floor: default_quantitative_sample_floor(),
        }
    }
}

fn default_quantitative_sample_floor() -> empiroar_core::phenotype::QuantitativeSampleFloor {
    empiroar_core::phenotype::QuantitativeSampleFloor::default_floor()
}

impl SimpleWgrConfig {
    /// Replace the quantitative complete-sample floor. Functional so a
    /// constructed config and the CLI share one assignment.
    pub fn with_quantitative_sample_floor(
        mut self,
        floor: empiroar_core::phenotype::QuantitativeSampleFloor,
    ) -> Self {
        self.quantitative_sample_floor = floor;
        self
    }
}
/// The run's one trait-type rule: the parsed `--trait-type`, or `Detect`
/// when it is omitted. The case-count check, the sample intersection and
/// every cohort's fit use this value.
fn resolved_trait_type(trait_type: Option<&str>) -> Result<PhenotypeType, Box<dyn Error>> {
    Ok(trait_type
        .map(str::parse)
        .transpose()?
        .unwrap_or(PhenotypeType::Detect))
}

/// Run WGR LOCO generation under one run session.
///
/// The run id comes from `config.annotations` (generated when absent). The
/// sidecar follows the admitted write mode, so an error-if-exists rerun of a
/// finished id fails before any partition is written, and a failure after the
/// id is assigned leaves `status=failed`.
pub fn run_simple_wgr_loco_generation(config: SimpleWgrConfig) -> Result<(), Box<dyn Error>> {
    run_simple_wgr_with_occurrences(
        config,
        CaseCountGate::off(),
        BTreeSet::new(),
        ParameterSource::Cli,
        false,
    )
}

/// Run WGR LOCO generation with a binary case-count gate.
///
/// An explicit quantitative trait type plus an active gate is rejected
/// before any repository is opened. Callers with no flag stay on
/// [`run_simple_wgr_loco_generation`], which passes an off gate.
pub fn run_simple_wgr_with_case_count_gate(
    config: SimpleWgrConfig,
    gate: CaseCountGate,
) -> Result<(), Box<dyn Error>> {
    run_simple_wgr_with_occurrences(config, gate, BTreeSet::new(), ParameterSource::Cli, false)
}

/// [`run_simple_wgr_with_case_count_gate`] with the boundary occurrence set.
///
/// `explicit` is the set of canonical field names the operator passed.
/// Membership, not equality with a default, decides `explicit` versus
/// `default`. `threads_explicit` covers `--threads` / the Python `threads`
/// keyword, which the occurrence extractor excludes.
pub fn run_simple_wgr_with_occurrences(
    config: SimpleWgrConfig,
    gate: CaseCountGate,
    explicit: BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<(), Box<dyn Error>> {
    if config.block_size == 0 {
        return Err("--block-size must be at least 1: a block holds at least one variant".into());
    }
    let trait_type = resolved_trait_type(config.trait_type.as_deref())?;
    if gate.is_active() && trait_type == PhenotypeType::Quantitative {
        return Err(
            "--min-case-count and --min-control-count require a binary trait; --trait-type quantitative was set"
                .into(),
        );
    }
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        config.write_mode,
        "wgr",
        "per-(sample set, chromosome, phenotype) LOCO partitions",
    )?
    .mode();
    let invocation = crate::parameter_report::WgrInvocation {
        config,
        gate,
        explicit,
        source,
        threads_explicit,
    };
    let report = invocation
        .parameter_report()
        .map_err(|error| format!("WGR parameter report: {error}"))?;
    let config = &invocation.config;
    let gate = &invocation.gate;
    let opened = RunSession::open(
        WGR_RUN,
        config.annotations.clone(),
        config.output_path.trim_end_matches('/'),
        write_mode,
    );
    let session = match opened {
        Ok(session) => session,
        Err(error) => {
            report.log(
                "wgr",
                config.annotations.run_id.as_ref().map(|id| id.as_str()),
            );
            return Err(error.into());
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("wgr", Some(session.run_id().as_str()));
    let config = config.clone();
    let gate = gate.clone();
    session.run(
        |session| {
            Ok((
                (),
                generate_loco_offsets(&config, &gate, &trait_type, session, write_mode)?,
            ))
        },
        || empty_payload(&config, &gate),
    )
}

/// Write the columns the covariate file contributed into the parameter
/// report. The startup banner still shows the requested list; the sidecar
/// and a later read of the report show the columns the model used.
fn record_resolved_covariates(
    session: &RunSession,
    found: &[String],
) -> Result<(), Box<dyn Error>> {
    let value = if found.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::json!(found)
    };
    let report = session
        .parameter_report()
        .replace_value("covariate_list", value)
        .map_err(|error| format!("WGR parameter report: {error}"))?;
    session.set_parameter_report(report);
    Ok(())
}

/// Write the canonical target chromosomes into the parameter report so the
/// sidecar records the partitions the run emits, not the typed spelling.
fn record_resolved_target_chromosomes(
    session: &RunSession,
    requested: &[String],
    resolved: &TargetChromosomes,
) -> Result<(), Box<dyn Error>> {
    if requested == resolved.as_slice() {
        return Ok(());
    }
    info!(
        "Target chromosomes {:?} resolved to {:?}",
        requested,
        resolved.as_slice()
    );
    let report = session
        .parameter_report()
        .replace_value("target_chromosomes", serde_json::json!(resolved.as_slice()))
        .map_err(|error| format!("WGR parameter report: {error}"))?;
    session.set_parameter_report(report);
    Ok(())
}

/// Schema-valid payload for a run that exported no cohort.
fn empty_payload(config: &SimpleWgrConfig, gate: &CaseCountGate) -> WgrRunMetadata {
    crate::metadata::failed_run_payload(
        crate::parameter_report::configured_inputs(config),
        crate::parameter_report::run_settings(config, gate),
    )
}

fn generate_loco_offsets(
    config: &SimpleWgrConfig,
    gate: &CaseCountGate,
    trait_type: &PhenotypeType,
    session: &RunSession,
    write_mode: WriteMode,
) -> Result<RunReport<WgrRunMetadata>, Box<dyn Error>> {
    info!("Running WGR LOCO generation");
    info!("   Write mode: {write_mode:?}");

    let resource_profile_session = ResourceProfileSession::start(ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: Duration::from_secs_f64(config.resource_profile_interval_seconds),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    });
    let exported = match export_cohorts(config, gate, trait_type, session, write_mode) {
        Ok(exported) => exported,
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
        // The time-series sink can live under a different (remote) root
        // than the run output, so its backend consumes the accepted
        // storage policy, exactly like the output root — a local path
        // never consults the owner. Unlike GWAS, a failed time-series
        // write fails the WGR run.
        let timeseries_storage = empiroar_storage::create_storage_backend(timeseries_path)
            .map_err(|e| -> Box<dyn Error> { e })?;
        write_resource_profile_timeseries(samples, timeseries_path, timeseries_storage.as_ref())
            .map_err(|e| -> Box<dyn Error> { e.to_string().into() })?;
    }

    let Some((records, global_sample_intersection)) = exported else {
        return Ok(RunReport::ok(empty_payload(config, gate)));
    };
    let report = crate::metadata::wgr_run_report(
        records,
        global_sample_intersection,
        resource_profile_outcome.summary,
    )?;
    info!("WGR LOCO generation completed successfully");
    info!(
        "   Partitioned LOCO files saved to: {}",
        session.output_root()
    );
    Ok(report)
}

/// Export every planned cohort's offsets. `None` when append-skip-existing
/// finds every partition already written.
fn export_cohorts(
    config: &SimpleWgrConfig,
    gate: &CaseCountGate,
    phenotype_type: &PhenotypeType,
    session: &RunSession,
    write_mode: WriteMode,
) -> Result<Option<(Vec<CohortExportRecord>, GlobalSampleIntersection)>, Box<dyn Error>> {
    let partition_columns = vec![
        "sample_set_id".to_string(),
        "chrom".to_string(),
        "phenotype_id".to_string(),
    ];

    let (genotype_repo, all_sample_ids, phenotype_repo, cohort_plan, target_chromosomes) = empiroar_runtime::span_block!(
        "commands.run_simple_wgr_loco_generation.preflight_partitions",
        {
            let parallel_row_groups = config.num_threads;
            info!(
                "Using {} parallel row groups for concurrent loading",
                parallel_row_groups
            );

            // The genotype dataset open consumes the accepted storage
            // policy when the dataset is remote (runtime acquired lazily
            // before store construction); a local dataset never consults
            // the owner. The row-group width stays a function of the
            // thread budget (decode parallelism), which is why
            // `num_threads` appears here and no storage count does.
            let genotype_repo = Arc::new(ParquetGenotypeRepository::new_with_config(
                &config.genetic_data_path,
                parallel_row_groups,
            )?);
            let entity_type = genotype_repo.genetic_entity_type();
            if !entity_type.is_positional() {
                return Err(format!(
                    "WGR is defined only for single-variant (positional) datasets; dataset \
                     entity type is {entity_type}. Legacy datasets without an entity type are \
                     treated as single variants."
                )
                .into());
            }
            let all_sample_ids = genotype_repo.metadata.sample_ids.clone();
            let dataset_chromosomes = genotype_repo.dataset_chromosomes();
            let target_chromosomes =
                TargetChromosomes::resolve(&config.chromosomes, &dataset_chromosomes)
                    .map_err(|err| format!("--target-chromosomes: {err}"))?;
            record_resolved_target_chromosomes(session, &config.chromosomes, &target_chromosomes)?;

            let phenotype_repo = Arc::new(
                ParquetWidePhenotypeRepo::new(
                    &config.phenotype_data_path,
                    all_sample_ids.clone(),
                    Some(config.sample_id_column.clone()),
                )
                .with_kept_scan_budget(0),
            );

            // The output backend consumes the accepted storage policy: a
            // remote output root acquires its runtime lazily before the
            // store is constructed; a local root never consults the owner.
            let storage =
                empiroar_storage::create_storage_backend(config.output_path.trim_end_matches('/'))
                    .map_err(|e| -> Box<dyn Error> { e })?;
            // Propagated, never degraded: this set drives both the
            // error-if-exists conflict check below and the skip-existing work
            // manifest, so an empty set from a failed listing would silently
            // rewrite completed partitions. One work filter owns the scanned
            // set for both, so the scan result is moved in once rather than
            // cloned per consumer (the GWAS preflight shares this shape).
            let existing_partitions = empiroar_storage::scan_existing_partitions_with_storage(
                config.output_path.trim_end_matches('/'),
                &partition_columns,
                storage.as_ref(),
            )
            .map_err(|e| -> Box<dyn Error> { e })?;
            let existing_filter = empiroar_storage::PartitionWorkFilter::new(
                existing_partitions,
                partition_columns.to_vec(),
            );

            let sample_index = SampleIndex::from_borrowed(&all_sample_ids);
            let cohort_plan = WgrCohortPlan::resolve(WgrCohortPlanRequest {
                sample_set_id: &config.sample_set_id,
                sample_set_config: config.sample_set_config.as_deref(),
                sample_sets: &config.sample_sets,
                variant_qc: &config.variant_qc,
                variants: config.variants.as_deref(),
                dataset_chromosomes: &dataset_chromosomes,
                sample_index: &sample_index,
            })?;
            let planned_sample_set_ids: Vec<String> = cohort_plan
                .cohorts
                .iter()
                .map(|cohort| cohort.sample_set_id().to_string())
                .collect();

            if write_mode == WriteMode::ErrorIfExists
                && !existing_filter.existing_partitions().is_empty()
            {
                // Must render byte-identically to the write path so
                // `starts_with` conflict detection stays correct. Check every
                // planned cohort: a finished EUR partition must not skip AFR,
                // and must not hide an AFR conflict.
                let mut conflicts: Vec<&String> = Vec::new();
                for sample_set_id in &planned_sample_set_ids {
                    let sample_set_prefix = format!(
                        "{}/",
                        empiroar_storage::partition_encoding::build_partition_segment(
                            "sample_set_id",
                            sample_set_id,
                        )?
                    );
                    conflicts.extend(
                        existing_filter
                            .existing_partitions()
                            .iter()
                            .filter(|p| p.starts_with(&sample_set_prefix)),
                    );
                }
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

            // Intersect any user-supplied phenotype list with the columns any
            // file of the phenotype table holds. WGR drops missing
            // phenotypes during sample intersection, so a partition on disk can
            // only ever exist for an available phenotype; filter-only-but-
            // missing IDs would otherwise bloat the manifest's "remaining"
            // count and prevent the early-exit short-circuit on a cached run.
            let available_phenotype_ids = phenotype_repo.get_available_phenotype_ids()?;
            let phenotype_ids: Vec<String> = if !config.target_phenotypes.is_empty() {
                let available: HashSet<&String> = available_phenotype_ids.iter().collect();
                config
                    .target_phenotypes
                    .iter()
                    .filter(|id| available.contains(id))
                    .cloned()
                    .collect()
            } else {
                available_phenotype_ids
            };

            if let Some(manifest) = empiroar_storage::compute_skip_manifest(
                write_mode,
                &existing_filter,
                &planned_sample_set_ids,
                &target_chromosomes.emitted(&dataset_chromosomes),
                &phenotype_ids,
            ) {
                if manifest.is_empty() {
                    info!("{}", empiroar_storage::ALL_PARTITIONS_EXIST_LOG);
                    return Ok(None);
                }
            }

            Ok::<_, Box<dyn Error>>((
                genotype_repo,
                all_sample_ids,
                phenotype_repo,
                cohort_plan,
                target_chromosomes,
            ))
        }
    )?;

    let covariate_repo = empiroar_runtime::span_block!(
        "commands.run_simple_wgr_loco_generation.load_repositories",
        {
            if let Some(ref cov_list) = config.covariate_list {
                info!("Requested covariates: {}", cov_list.join(", "));
            } else {
                info!("Covariates: every non-id column");
            }
            let covariate_repo = Arc::new(ParquetCovariateRepository::new_with_covariates(
                config.covariate_data_path.clone(),
                all_sample_ids.clone(),
                Some(config.sample_id_column.clone()),
                config.covariate_list.clone(),
            ));

            Ok::<_, Box<dyn Error>>(covariate_repo)
        }
    )?;

    let (wgr_intersection, complete_cohorts) = empiroar_runtime::span_block!(
        "commands.run_simple_wgr_loco_generation.sample_intersection",
        {
            let mut intersection_builder = SampleIntersectionBuilder::new(all_sample_ids.len());
            intersection_builder.populate_from_phenotype_repo(
                phenotype_repo.as_ref(),
                &config.target_phenotypes,
                Some(phenotype_type.clone()),
            )?;

            let validation = covariate_repo.validate_covariates()?;
            if validation.found.is_empty() {
                return Err(format!(
                    "No valid covariates found at '{}'",
                    config.covariate_data_path
                )
                .into());
            }
            info!(
                "Using {} covariates: {}",
                validation.found.len(),
                validation.found.join(", ")
            );
            record_resolved_covariates(session, &validation.found)?;
            let complete_cohorts = resolve_complete_cohorts(
                &cohort_plan.cohorts,
                &all_sample_ids,
                &intersection_builder.phenotype_available_bitmap(),
                covariate_repo.as_ref(),
                &validation.found,
                MissingCovariatePolicy::from_allow_missing(config.allow_missing_covariates),
            )?;
            let covariate_row_count = covariate_repo.get_available_sample_ids()?.len();
            intersection_builder
                .set_covariate_bitmap(complete_cohorts.complete_mask, covariate_row_count);
            let wgr_intersection = intersection_builder.build();

            info!(
                "Sample intersection: {} genotype, {} covariate -> {} intersected",
                all_sample_ids.len(),
                covariate_row_count,
                wgr_intersection.intersected_count()
            );

            Ok::<_, Box<dyn Error>>((wgr_intersection, complete_cohorts.per_cohort))
        }
    )?;

    let output_path = session.output_root();
    // The export backend consumes the same accepted policy as the
    // preflight backend above and can never see a differently sized
    // runtime.
    let storage = empiroar_storage::create_storage_backend(output_path)
        .map_err(|e| -> Box<dyn Error> { e })?;
    let mut annotations = session.annotations().clone();
    annotations.run_id = Some(session.run_id().clone());
    let mut cohort_records: Vec<CohortExportRecord> = Vec::with_capacity(cohort_plan.cohorts.len());
    for (cohort, complete) in cohort_plan.cohorts.iter().zip(complete_cohorts) {
        let record =
            empiroar_runtime::span_block!("commands.run_simple_wgr_loco_generation.cohort", {
                run_one_cohort(
                    config,
                    gate,
                    cohort,
                    complete,
                    &cohort_plan.selection_plan,
                    &target_chromosomes,
                    genotype_repo.clone(),
                    phenotype_repo.clone(),
                    covariate_repo.clone(),
                    &wgr_intersection,
                    phenotype_type.clone(),
                    output_path,
                    storage.as_ref(),
                    &annotations,
                    write_mode,
                )
            })?;
        cohort_records.push(record);
    }
    Ok(Some((
        cohort_records,
        wgr_intersection.global_intersection().clone(),
    )))
}

/// Complete-covariate samples per cohort, plus their union as a master-index mask.
struct CompleteCovariateCohorts {
    /// Parallel to the cohort plan.
    per_cohort: Vec<CompleteCovariateCohort>,
    complete_mask: Bitmap,
}

/// Resolve every cohort's covariate completeness from one scan, before any
/// cohort writes output.
///
/// A cohort's universe is its genotype members that also have a phenotype.
/// The scan covers the union of those universes, so a sample in no cohort is
/// never evaluated, and each cohort's report counts only its own members.
fn resolve_complete_cohorts(
    cohorts: &[WgrCohort],
    all_sample_ids: &[String],
    phenotype_available: &Bitmap,
    covariate_repo: &dyn CovariateRepository,
    used_columns: &[String],
    policy: MissingCovariatePolicy,
) -> Result<CompleteCovariateCohorts, Box<dyn Error>> {
    let mut union_mask = Bitmap::new();
    for cohort in cohorts {
        union_mask |= &cohort.sample_set.samples;
    }
    union_mask &= phenotype_available;
    let universe = CovariateUniverse::from_analysis_cohort(
        union_mask
            .iter()
            .map(|idx| all_sample_ids[idx as usize].clone())
            .collect(),
    );
    let completeness = covariate_repo.sample_completeness(universe.as_slice(), used_columns)?;

    let per_cohort = cohorts
        .iter()
        .map(|cohort| {
            let members = cohort.intersected_sample_ids(all_sample_ids, phenotype_available);
            policy.resolve_for(
                &[cohort.sample_set_id()],
                completeness.restrict_to(&members),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Every universe sample belongs to some cohort, so the union's complete
    // samples are exactly the union of each cohort's complete samples.
    let complete: HashSet<&str> = completeness
        .complete_ids()
        .iter()
        .map(String::as_str)
        .collect();
    let complete_mask = union_mask
        .iter()
        .filter(|&idx| complete.contains(all_sample_ids[idx as usize].as_str()))
        .collect();
    Ok(CompleteCovariateCohorts {
        per_cohort,
        complete_mask,
    })
}

fn run_one_cohort(
    config: &SimpleWgrConfig,
    gate: &CaseCountGate,
    cohort: &WgrCohort,
    complete: CompleteCovariateCohort,
    selection_plan: &empiroar_identity::variant_selection_plan::VariantSelectionPlan,
    target_chromosomes: &TargetChromosomes,
    genotype_repo: Arc<dyn GenotypeRepository>,
    phenotype_repo: Arc<dyn PhenotypeRepository>,
    covariate_repo: Arc<dyn CovariateRepository>,
    wgr_intersection: &SampleIntersectionResult,
    phenotype_type: PhenotypeType,
    output_path: &str,
    storage: &dyn empiroar_storage::StorageBackend,
    annotations: &RunAnnotations,
    write_mode: WriteMode,
) -> Result<CohortExportRecord, Box<dyn Error>> {
    let sample_set_id = cohort.sample_set_id().to_string();
    let covariate_missingness = CovariateMissingnessMetadata::from(&complete);
    let intersected_sample_ids = complete.into_sample_ids();
    if intersected_sample_ids.is_empty() {
        return Err(format!(
            "Sample set '{sample_set_id}' has no samples in the phenotype/covariate intersection"
        )
        .into());
    }
    info!(
        "Cohort '{}': {} genotype samples, {} after intersection (dropped {} incomplete covariates)",
        sample_set_id,
        cohort.sample_set.sample_count(),
        intersected_sample_ids.len(),
        covariate_missingness.n_samples_dropped_missing_covariates
    );

    let loaded_folds = match &config.load_fold_assignments_path {
        Some(fold_path) => {
            // A remote fold-assignments source consumes the accepted
            // storage policy — a remote *input* read can never silently
            // size the shared runtime — while a local path never consults
            // the owner.
            let loaded = crate::fold_io::load_per_phenotype_fold_assignments(
                fold_path,
                &intersected_sample_ids,
            )
            .map_err(|e| format!("Failed to load fold assignments: {e}"))?;
            info!(
                "Loaded per-phenotype fold assignments for {} from {}: {} phenotypes",
                sample_set_id,
                fold_path,
                loaded.phenotype_folds.len()
            );
            Some(loaded.phenotype_folds)
        }
        None => None,
    };

    let mut runner = DefaultWgrRunner::new()
        .with_repositories(
            genotype_repo,
            phenotype_repo,
            covariate_repo,
            intersected_sample_ids,
        )
        .with_selection_plan(selection_plan.clone());
    if let Some(folds) = loaded_folds {
        runner = runner.with_loaded_per_phenotype_folds(folds);
    }
    if cohort.has_active_variant_filter() {
        runner = runner.with_variant_filter(CohortVariantFilter::from_cohort(cohort));
    }

    let level0_cache_dir =
        cohort_level0_cache_dir(config.level0_cache_dir.as_deref(), &sample_set_id);
    let wgr_config = WgrConfig {
        variants_per_block: config.block_size,
        prefetch_depth: config.prefetch_depth,
        phenotype_batch_size: config.phenotype_batch_size,
        sample_block_count: 1,
        cv_folds: 5,
        phenotype_type,
        chromosomes: target_chromosomes.as_slice().to_vec(),
        phenotype_ids: config.target_phenotypes.clone(),
        // The resolved `runtime.threads` budget the facade mapping selected —
        // the runner records it verbatim, never re-defaults.
        num_threads: config.num_threads,
        random_seed: None,
        enable_phenotype_covariate_verification: false,
        target_chromosome: None,
        enable_level0_caching: config.enable_level0_caching,
        level0_cache_dir,
        force_recompute_level0: config.force_recompute_level0,
        sample_set_id: sample_set_id.clone(),
        genotype_file_path: Some(config.genetic_data_path.clone()),
        phenotype_file_path: Some(config.phenotype_data_path.clone()),
        covariate_file_path: Some(config.covariate_data_path.clone()),
        covariate_list: config.covariate_list.clone(),
        allow_missing_covariates: config.allow_missing_covariates,
        write_mode,
        annotations: annotations.clone(),
        gram_strategy: config.gram_strategy,
        emit_fold_assignments: config.emit_fold_assignments,
        load_fold_assignments_path: config.load_fold_assignments_path.clone(),
        case_count_gate: gate.clone(),
        quantitative_sample_floor: config.quantitative_sample_floor,
        level0_schedule: config.level0_schedule.clone(),
    };

    let results = runner.run_loco_generation_with_output(&wgr_config, Some(output_path))?;
    log_cohort_summary(&sample_set_id, &results);

    let (_, sample_set_phenotype_counts) =
        wgr_intersection.compute_sample_set_counts(&cohort.sample_set.samples);
    let export_context = WgrExportContext {
        global_sample_intersection: wgr_intersection.global_intersection().clone(),
        sample_set_phenotype_counts,
        genotype_file_sample_count: cohort.sample_set.sample_count() as usize,
        per_phenotype_counts: results.per_phenotype_counts.clone(),
        covariate_missingness: Some(covariate_missingness),
    };
    let options = LocoExportOptions {
        sample_set_source_path: cohort.source_path.clone(),
        variant_qc: None,
        variant_list_source: cohort.variant_list_source.clone(),
        gated_phenotypes: results.gated_phenotypes.clone(),
        quantitative_floor_skips: results.quantitative_floor_skips.clone(),
    };
    let mut record = runner.export_partitioned_loco_offsets_with(
        &results.loco_offsets,
        &sample_set_id,
        output_path,
        &wgr_config,
        &results.timing,
        storage,
        &results.failed_phenotypes,
        &results.per_phenotype_convergence,
        &export_context,
        &options,
    )?;
    if cohort.has_active_variant_filter() {
        record.sample_set.variant_qc = Some(WgrVariantQcMetadata::from_resolved(
            &cohort.variant_qc,
            cohort.variant_list_filter_source.clone(),
            cohort
                .variant_allowlist
                .as_ref()
                .map(|ids| ids.len() as u64),
            runner.variant_filter_stats().cloned(),
        ));
    }
    Ok(record)
}

/// Each cohort caches under its own subdirectory; the runner adds the
/// universe and phenotype directories below it. Two cohorts can fit the same
/// samples with different variant filters, so their Level 0 blocks differ, and
/// a shared directory would make each cohort's run rewrite the other's cache.
/// With no configured directory there is no cache.
fn cohort_level0_cache_dir(configured: Option<&str>, sample_set_id: &str) -> Option<String> {
    configured.map(|dir| format!("{}/{}", dir.trim_end_matches('/'), sample_set_id))
}

fn log_cohort_summary(sample_set_id: &str, results: &crate::entities::WgrResults) {
    info!("WGR cohort '{sample_set_id}' summary:");
    info!(
        "   Total runtime: {:.2}s",
        results.timing.total_time_seconds
    );
    info!(
        "   Phenotypes processed: {}",
        results.processing_metadata.n_phenotypes_processed
    );
    if results.processing_metadata.n_phenotypes_failed > 0 {
        warn!(
            "   Phenotypes failed: {}",
            results.processing_metadata.n_phenotypes_failed
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{cohort_level0_cache_dir, resolved_trait_type};
    use empiroar_repos::phenotype_repo::PhenotypeType;

    /// An omitted flag detects; a given one is parsed by `PhenotypeType`.
    #[test]
    fn an_omitted_trait_type_detects() {
        assert_eq!(resolved_trait_type(None).unwrap(), PhenotypeType::Detect);
        assert_eq!(
            resolved_trait_type(Some("quantitative")).unwrap(),
            PhenotypeType::Quantitative
        );
        assert!(resolved_trait_type(Some("ordinal")).is_err());
    }

    #[test]
    fn no_configured_cache_dir_means_no_cache() {
        assert_eq!(cohort_level0_cache_dir(None, "EUR"), None);
    }

    #[test]
    fn configured_cache_dir_gets_one_subdirectory_per_cohort() {
        assert_eq!(
            cohort_level0_cache_dir(Some("/cache"), "EUR").as_deref(),
            Some("/cache/EUR")
        );
        assert_eq!(
            cohort_level0_cache_dir(Some("/cache/"), "AFR").as_deref(),
            Some("/cache/AFR")
        );
    }
}

#[cfg(test)]
mod failed_sidecar_tests {
    use empiroar_runtime::run_metadata::RunId;
    use empiroar_storage::WriteMode;

    use super::{run_simple_wgr_loco_generation, SimpleWgrConfig};

    /// A direct config with a block of no variants is refused before the
    /// run opens anything, naming the flag.
    #[test]
    fn a_block_of_no_variants_is_refused() {
        let config = SimpleWgrConfig {
            block_size: 0,
            ..SimpleWgrConfig::default()
        };
        let refusal = run_simple_wgr_loco_generation(config)
            .expect_err("refused")
            .to_string();
        assert!(
            refusal.contains("--block-size must be at least 1"),
            "{refusal}"
        );
    }

    #[test]
    fn failed_wgr_run_writes_failed_sidecar() {
        let temp = tempfile::tempdir().expect("temp dir");
        let output = temp.path().to_string_lossy().to_string();
        let annotations = empiroar_runtime::run_metadata::RunAnnotations {
            run_id: Some(RunId::parse("failed-wgr-1").unwrap()),
            description: Some("failed wgr".to_string()),
            tags: vec!["failed".to_string()],
        };

        let config = SimpleWgrConfig {
            genetic_data_path: String::new(),
            phenotype_data_path: "unused-phenotype-path".to_string(),
            covariate_data_path: String::new(),
            output_path: output,
            num_threads: 1,
            target_phenotypes: Vec::new(),
            chromosomes: Vec::new(),
            block_size: 100,
            prefetch_depth: 0,
            phenotype_batch_size: None,
            enable_level0_caching: false,
            level0_cache_dir: None,
            force_recompute_level0: false,
            trait_type: None,
            sample_set_id: "test".to_string(),
            sample_set_config: None,
            sample_sets: Vec::new(),
            variants: None,
            variant_qc: empiroar_variant_ops::VariantQcCliPolicy::default(),
            covariate_list: None,
            allow_missing_covariates: false,
            write_mode: WriteMode::AppendSkipExisting,
            annotations,
            gram_strategy: crate::GramStrategy::default(),
            emit_fold_assignments: false,
            load_fold_assignments_path: None,
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 1.0,
            resource_profile_output_timeseries: None,
            sample_id_column: "IID".to_string(),
            level0_schedule: crate::entities::Level0Schedule::InMemory,

            quantitative_sample_floor:
                empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(),
        };

        run_simple_wgr_loco_generation(config).expect_err("missing genotype path must fail");

        let sidecar = temp
            .path()
            .join("metadata")
            .join("wgr_run__failed-wgr-1.jsonl");
        assert!(
            sidecar.exists(),
            "expected failed sidecar at {}",
            sidecar.display()
        );
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sidecar).expect("read sidecar"))
                .expect("sidecar json");
        assert_eq!(json["status"], "failed");
        assert_eq!(json["run_id"], "failed-wgr-1");
        assert_eq!(json["description"], "failed wgr");
        assert_eq!(json["tags"], serde_json::json!(["failed"]));
        assert_eq!(
            json["analysis_specific"]["parameters"]["gram_strategy"],
            format!("{:?}", crate::GramStrategy::default())
        );
        let parameters = &json["analysis_specific"]["parameters"];
        assert_eq!(parameters["write_mode"], "append-skip-existing");
        assert_eq!(parameters["variants_per_block"], 100);
    }
}
