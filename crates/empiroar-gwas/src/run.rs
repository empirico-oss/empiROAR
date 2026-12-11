//! GWAS orchestration: config types and `run_gwas` entry point.

mod cohort;
mod config;
mod execute;
mod inputs;
mod meta_resume;
#[path = "run_partition_preflight.rs"]
mod partition_preflight;
mod prepare;
mod reports;
mod slice_budget;

#[cfg(test)]
mod binary_correction_gate_tests;
#[cfg(test)]
mod case_count_gate_tests;
#[cfg(test)]
mod covariate_completeness_wiring_tests;
#[cfg(test)]
mod firth_se_meta_tests;
#[cfg(test)]
mod implicit_cohort_loco_tests;
#[cfg(test)]
mod inline_replay_parity_tests;
#[cfg(test)]
mod is_result_leaf_tests;
#[cfg(test)]
mod lifecycle_tests;
#[cfg(test)]
mod loco_scope_tests;
#[cfg(test)]
mod loco_trait_type_tests;
#[cfg(test)]
mod memory_budget_tests;
#[cfg(test)]
mod meta_naming_tests;
#[cfg(test)]
mod preflight_scan_tests;
#[cfg(test)]
mod quantitative_sample_floor_tests;
#[cfg(test)]
mod resolved_partition_validation_tests;
#[cfg(test)]
mod resume_tests;
#[cfg(test)]
mod row_group_batching_tests;
#[cfg(test)]
mod target_chromosome_tests;

pub use crate::slice_cost_model::MemoryBudget;
pub use config::defaults;
pub use config::{
    resolve_compaction_workers, resolve_min_effective_mac_filter, FirthSe, GwasConfig,
    PhenotypeSlicing, VariantQcCliPolicy, DEFAULT_COMPACTION_WORKER_CAP,
};
pub use execute::{
    execute_gwas_analysis, execute_gwas_analysis_with_occurrences,
    execute_gwas_analysis_with_report_flags, execute_gwas_analysis_with_shared_handles,
    open_genotype_repository, setup_gwas_environment, SharedRunHandles,
};

#[cfg(test)]
pub(super) use cohort::{
    analysis_cohort, resolve_complete_covariate_cohort, ResolvedCovariateCohort,
};
#[cfg(test)]
pub(super) use execute::{derive_row_groups_per_batch, execute_persisted_body, InlineMetaPlan};
#[cfg(test)]
pub(super) use inputs::RunInputs;
#[cfg(test)]
pub(super) use partition_preflight::{
    preflight_existing_partitions, resolve_chromosome_request, validate_resolved_partition_values,
};
#[cfg(test)]
pub(super) use prepare::prepare_gwas_pipeline;
#[cfg(test)]
pub(super) use reports::{inline_meta_sample_set_requirement, log_loco_scope};

/// Identify result rows at `path` under the output `root` without assuming
/// a run's leaf basename. Sharing this predicate keeps lifecycle, case-count
/// and LOCO assertions aligned while excluding metadata and log parquet from
/// their output scans. Only components relative to `root` may exclude a
/// path: a root — or any ancestor of it — named `metadata` or `logs` still
/// yields its result leaves, root-relative `metadata/` and `logs/` subtrees
/// are never result rows, and a path outside `root` is not a result row.
#[cfg(test)]
fn is_result_leaf(root: &std::path::Path, path: &std::path::Path) -> bool {
    let Ok(relative) = path.strip_prefix(root) else {
        return false;
    };
    relative.extension().is_some_and(|e| e == "parquet")
        && !relative
            .components()
            .any(|c| c.as_os_str() == "metadata" || c.as_os_str() == "logs")
}
