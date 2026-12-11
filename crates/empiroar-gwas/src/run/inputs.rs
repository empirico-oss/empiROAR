//! The inputs a GWAS run opens.
//!
//! The identity inputs (genotype and phenotype repositories, chromosomes,
//! phenotype plan, sample-set configs) are opened first; the cohort inputs
//! (sample-set members, covariates, LOCO roots) after the partition
//! preflight, where they were read before `--memory-budget`, so a run whose
//! partitions all exist returns without reading them. A budgeted run opens
//! both before its run-metadata session, so a budget it cannot meet is
//! refused with no output and no sidecar. Every other error reaches the
//! session.

use std::collections::HashSet;
use std::error::Error;
use std::sync::Arc;

use log::{debug, info};

use empiroar_core::chromosome::selection::ChromosomeSelection;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_core::PhenotypePlan;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::sample_set_config::{
    create_sample_sets_from_configs, MultiAncestrySampleSetConfig,
};
use empiroar_identity::sample_utils::{SampleIndex, SampleSet};
use empiroar_identity::wide_phenotype_table::DEFAULT_KEPT_SCAN_BUDGET;
use empiroar_repos::covariate_repo::{CovariateRepository, ParquetCovariateRepository};
use empiroar_repos::phenotype_repo::{ParquetWidePhenotypeRepo, PhenotypeRepository};

use super::cohort::resolve_configured_sample_sets;
use super::config::PhenotypeSlicing;
use super::partition_preflight::resolve_chromosome_request;
use super::slice_budget;
use super::{open_genotype_repository, GwasConfig, SharedRunHandles};
use crate::loco_offset_repo::LocoOffsetCache;
use crate::metadata::{SchedulingEstimate, SliceWidthSource};

/// Why a run stopped before it scanned.
#[derive(Debug)]
pub(crate) enum InputsError {
    /// A memory budget the run cannot meet, or `auto` with no detectable
    /// memory. Refused before the run's session starts: no sidecar.
    Budget(Box<dyn Error>),
    /// Anything else. A persisted run records it as a failed run.
    Failed(Box<dyn Error>),
}

impl InputsError {
    pub(crate) fn into_error(self) -> Box<dyn Error> {
        match self {
            Self::Budget(error) | Self::Failed(error) => error,
        }
    }
}

impl From<Box<dyn Error>> for InputsError {
    fn from(error: Box<dyn Error>) -> Self {
        Self::Failed(error)
    }
}

/// How the run's phenotype table is opened.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PhenotypeTableOptions {
    /// Estimated bytes of parsed footers kept across loads.
    pub(super) kept_scan_budget: usize,
}

impl Default for PhenotypeTableOptions {
    fn default() -> Self {
        Self {
            kept_scan_budget: DEFAULT_KEPT_SCAN_BUDGET,
        }
    }
}

/// Where prepare gets its inputs.
pub(crate) enum RunInputs {
    /// Open them in prepare, reusing what the caller shares.
    Shared {
        handles: SharedRunHandles,
        table: PhenotypeTableOptions,
        /// The `--phenotype-batch-size` schedule; `None` is one pass.
        schedule: Option<SchedulingEstimate>,
    },
    /// Opened before the run's session, with the width a budget admits.
    Budgeted(Box<BudgetedInputs>),
}

/// A budgeted run's inputs, opened before its session.
pub(crate) struct BudgetedInputs {
    pub(super) inputs: OpenedInputs,
    pub(super) cohort: CohortInputs,
}

impl RunInputs {
    /// Where a run's inputs come from: shared handles prepare opens from,
    /// or, for a memory budget, every input opened now with the width the
    /// budget admits, so a budget the run cannot meet fails before its
    /// session writes anything.
    pub(crate) fn resolve(
        config: &GwasConfig,
        handles: SharedRunHandles,
        table: PhenotypeTableOptions,
    ) -> Result<Self, InputsError> {
        let PhenotypeSlicing::Budget(budget) = config.phenotype_slicing else {
            return Ok(Self::Shared {
                handles,
                table,
                schedule: explicit_schedule(config),
            });
        };
        let mut inputs = OpenedInputs::open(config, handles, table)?;
        let sample_set_configs = resolve_configured_sample_sets(config)?;
        let cohort = OpenedCohort::open(config, &inputs, sample_set_configs.as_deref())?;
        let decision = slice_budget::decide(budget, config, &inputs, &cohort)?;
        inputs.phenotype_repo = inputs
            .phenotype_repo
            .with_pass_scan_budget(decision.pass_scan_budget);
        Ok(Self::Budgeted(Box::new(BudgetedInputs {
            inputs,
            cohort: CohortInputs::opened(sample_set_configs, cohort, decision.schedule),
        })))
    }

    /// The slice width chosen before the session: the budget's, or the
    /// `--phenotype-batch-size` value. `None` for a one-pass run. The runner
    /// scans at this width and the sidecar records it.
    pub(super) fn schedule(&self) -> Option<SchedulingEstimate> {
        match self {
            Self::Shared { schedule, .. } => *schedule,
            Self::Budgeted(budgeted) => budgeted.cohort.schedule,
        }
    }

    /// The identity inputs, and the cohort inputs still to open or open.
    pub(super) fn open(
        self,
        config: &GwasConfig,
    ) -> Result<(OpenedInputs, CohortInputs), Box<dyn Error>> {
        match self {
            Self::Shared {
                handles,
                table,
                schedule,
            } => Ok((
                OpenedInputs::open(config, handles, table)?,
                CohortInputs::pending(schedule),
            )),
            Self::Budgeted(budgeted) => Ok((budgeted.inputs, budgeted.cohort)),
        }
    }
}

/// One cohort input: read early, before the session, by a budget, or
/// deferred to where prepare reads it.
pub(super) enum Early<T> {
    Read(T),
    Deferred,
}

impl<T> Early<T> {
    /// The value read early, or `open`'s.
    pub(super) fn or_open(self, open: impl FnOnce() -> T) -> T {
        match self {
            Self::Read(value) => value,
            Self::Deferred => open(),
        }
    }

    /// The value read early, or `open`'s result.
    pub(super) fn or_try_open<E>(self, open: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
        match self {
            Self::Read(value) => Ok(value),
            Self::Deferred => open(),
        }
    }
}

/// The schedule `--phenotype-batch-size` fixes before any input opens.
pub(super) fn explicit_schedule(config: &GwasConfig) -> Option<SchedulingEstimate> {
    config
        .phenotype_slicing
        .explicit_width()
        .map(|width| SchedulingEstimate {
            source: SliceWidthSource::Explicit,
            width,
        })
}

/// A run's cohort inputs and slice schedule. Without a budget each input
/// is read where it was before `--memory-budget`; a budget read them all
/// before the session.
pub(super) struct CohortInputs {
    pub(super) sample_set_configs: Early<Option<Vec<MultiAncestrySampleSetConfig>>>,
    pub(super) sample_sets: Early<Option<Vec<SampleSet>>>,
    pub(super) covariates: Early<Option<OpenedCovariates>>,
    /// [`loco_roots`].
    pub(super) loco_roots: Early<Vec<(String, Option<String>)>>,
    /// `None` is one pass.
    pub(super) schedule: Option<SchedulingEstimate>,
}

impl CohortInputs {
    fn pending(schedule: Option<SchedulingEstimate>) -> Self {
        Self {
            sample_set_configs: Early::Deferred,
            sample_sets: Early::Deferred,
            covariates: Early::Deferred,
            loco_roots: Early::Deferred,
            schedule,
        }
    }

    fn opened(
        sample_set_configs: Option<Vec<MultiAncestrySampleSetConfig>>,
        cohort: OpenedCohort,
        schedule: SchedulingEstimate,
    ) -> Self {
        Self {
            sample_set_configs: Early::Read(sample_set_configs),
            sample_sets: Early::Read(cohort.sample_sets),
            covariates: Early::Read(cohort.covariates),
            loco_roots: Early::Read(cohort.loco_roots),
            schedule: Some(schedule),
        }
    }
}

/// The inputs opened before the partition preflight: genotype and
/// phenotype repositories, chromosomes and the resolved phenotype plan.
pub(crate) struct OpenedInputs {
    pub(super) genotype_repo: Arc<ParquetGenotypeRepository>,
    pub(super) loco_offsets: Arc<LocoOffsetCache>,
    pub(super) sample_ids: Vec<String>,
    pub(super) sample_index: Arc<SampleIndex>,
    pub(super) dataset_coding: DatasetGenotypeCoding,
    /// Unique, in first-seen file-map order.
    pub(super) dataset_chromosomes: Vec<String>,
    pub(super) target_chromosomes: ChromosomeSelection,
    pub(super) phenotype_repo: ParquetWidePhenotypeRepo,
    pub(super) phenotype_plan: PhenotypePlan,
}

impl OpenedInputs {
    pub(super) fn open(
        config: &GwasConfig,
        handles: SharedRunHandles,
        table: PhenotypeTableOptions,
    ) -> Result<Self, Box<dyn Error>> {
        let SharedRunHandles {
            genotype_repository,
            loco_offsets,
        } = handles;
        let (genotype_repo, sample_ids, sample_index, dataset_coding, dataset_chromosomes) = empiroar_runtime::span_block!(
            "commands.execute_gwas_analysis.load_genotype_and_cache",
            {
                // A caller looping over conditioning rounds supplies the
                // handle so the open is not re-paid every round; a plain
                // run opens here.
                let genotype_repo = match genotype_repository {
                    Some(repo) => repo,
                    None => open_genotype_repository(&config.genetic_data_path, config.block_size)?,
                };
                let sample_ids = genotype_repo.metadata.sample_ids.clone();
                let sample_index = Arc::clone(genotype_repo.sample_index());
                let dataset_coding = DatasetGenotypeCoding::from_dataset_metadata(
                    genotype_repo.metadata.minor_allele_encoded,
                    genotype_repo.metadata.reference_used,
                );
                info!("Loaded {} sample IDs from genetic data", sample_ids.len());
                info!(
                    "Total variants in repository: {}",
                    genotype_repo.metadata.total_entity_count
                );
                if log::log_enabled!(log::Level::Debug) {
                    for (i, sample_id) in sample_ids.iter().take(5).enumerate() {
                        debug!("Sample ID [{}]: {}", i, sample_id);
                    }
                }
                // Metadata-only: no genotype row is decoded.
                let mut seen = HashSet::new();
                let dataset_chromosomes: Vec<String> = genotype_repo
                    .metadata
                    .file_mappings
                    .iter()
                    .filter(|mapping| seen.insert(mapping.chrom.as_str()))
                    .map(|mapping| mapping.chrom.clone())
                    .collect();
                Ok::<_, Box<dyn Error>>((
                    genotype_repo,
                    sample_ids,
                    sample_index,
                    dataset_coding,
                    dataset_chromosomes,
                ))
            }
        )?;
        // The one resolution of the chromosome request: the write plan, the
        // LOCO scope, and the runner's target filter read this canonical
        // list, so none of them can drop a requested chromosome. The run
        // parameter report keeps the raw request as provenance.
        let target_chromosomes =
            resolve_chromosome_request(&config.chromosomes, &dataset_chromosomes)?;

        let phenotype_repo = ParquetWidePhenotypeRepo::new(
            &config.phenotype_data_path,
            sample_ids.clone(),
            Some(config.sample_id_column.clone()),
        )
        .with_kept_scan_budget(table.kept_scan_budget);
        let phenotype_plan = config
            .phenotype_plan
            .clone()
            .resolve(phenotype_repo.get_available_phenotype_ids()?);

        Ok(Self {
            genotype_repo,
            loco_offsets,
            sample_ids,
            sample_index,
            dataset_coding,
            dataset_chromosomes,
            target_chromosomes,
            phenotype_repo,
            phenotype_plan,
        })
    }

    pub(super) fn phenotype_count(&self) -> usize {
        self.phenotype_plan.resolved_ids().len()
    }

    /// The dataset chromosomes the run scans.
    pub(super) fn planned_chromosomes(&self) -> Vec<&str> {
        if self.target_chromosomes.is_all() {
            self.dataset_chromosomes
                .iter()
                .map(String::as_str)
                .collect()
        } else {
            self.target_chromosomes
                .as_slice()
                .iter()
                .map(String::as_str)
                .collect()
        }
    }
}

/// The inputs opened after the partition preflight, or before the session
/// for a budget: sample-set members, covariates and LOCO roots.
pub(crate) struct OpenedCohort {
    pub(super) sample_sets: Option<Vec<SampleSet>>,
    /// [`loco_roots`].
    pub(super) loco_roots: Vec<(String, Option<String>)>,
    pub(super) covariates: Option<OpenedCovariates>,
    /// Whether the variant selection can drop row groups inside a
    /// chromosome.
    pub(super) prunes_row_groups: bool,
}

impl OpenedCohort {
    pub(super) fn open(
        config: &GwasConfig,
        inputs: &OpenedInputs,
        configs: Option<&[MultiAncestrySampleSetConfig]>,
    ) -> Result<Self, Box<dyn Error>> {
        let sample_sets = configs
            .map(|configs| create_sample_sets_from_configs(configs, &inputs.sample_index))
            .transpose()?;
        Ok(Self {
            sample_sets,
            loco_roots: loco_roots(config, configs),
            covariates: open_covariates(config, &inputs.sample_ids)?,
            prunes_row_groups: slice_budget::selection_may_prune_row_groups(config, configs),
        })
    }
}

/// Each configured set's resolved LOCO root, in set order. Without
/// configured sets, the implicit `all_samples` set's root.
pub(super) fn loco_roots(
    config: &GwasConfig,
    configs: Option<&[MultiAncestrySampleSetConfig]>,
) -> Vec<(String, Option<String>)> {
    jsonl_roots(configs)
        .into_iter()
        .map(|(sample_set_id, jsonl_root)| {
            let root = config
                .loco_root_config
                .resolve_root(sample_set_id, jsonl_root);
            (sample_set_id.to_string(), root)
        })
        .collect()
}

/// The override refusal over the sets [`loco_roots`] resolves. Under
/// `--allow-missing-loco-offsets` the rootless sets are recorded as
/// `loco_skip` instead.
pub(super) fn refuse_overrides_rooting_no_set(
    config: &GwasConfig,
    configs: Option<&[MultiAncestrySampleSetConfig]>,
) -> Result<(), String> {
    if config.allow_missing_loco_offsets {
        return Ok(());
    }
    config
        .loco_root_config
        .refuse_overrides_rooting_no_set(&jsonl_roots(configs))
}

/// Each run sample set with its JSONL LOCO root.
fn jsonl_roots(configs: Option<&[MultiAncestrySampleSetConfig]>) -> Vec<(&str, Option<&str>)> {
    match configs {
        Some(configs) => configs
            .iter()
            .map(|set| (set.sample_set_id.as_str(), set.loco_offsets_root.as_deref()))
            .collect(),
        None => vec![("all_samples", None)],
    }
}

/// A validated covariate table and the columns the run uses.
pub(super) struct OpenedCovariates {
    pub(super) repository: ParquetCovariateRepository,
    pub(super) found: Vec<String>,
    pub(super) missing: Vec<String>,
}

/// The covariate table, validated, when one is configured.
pub(super) fn open_covariates(
    config: &GwasConfig,
    sample_ids: &[String],
) -> Result<Option<OpenedCovariates>, Box<dyn Error>> {
    let Some(path) = config.covariate_data_path.as_deref() else {
        info!("No covariates specified - using intercept only");
        return Ok(None);
    };
    info!("Loading covariates from: {}", path);
    let repository = ParquetCovariateRepository::new_with_covariates(
        path,
        sample_ids.to_vec(),
        Some(config.sample_id_column.clone()),
        config.covariate_list.clone(),
    );
    let validation = repository
        .validate_covariates()
        .map_err(|e| format!("Failed to validate covariates: {}", e))?;
    if validation.found.is_empty() {
        return Err(format!("No valid covariates found at '{}'", path).into());
    }
    info!(
        "Using {} covariates: {}",
        validation.found.len(),
        validation.found.join(", ")
    );
    Ok(Some(OpenedCovariates {
        repository,
        found: validation.found,
        missing: validation.missing,
    }))
}
