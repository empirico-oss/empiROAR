//! Map `MetaArgs` (clap) to a resolved meta-analysis replay config.
//!
//! Pure arg→config mapping and validation only: method-descriptor lookup,
//! phenotype/chromosome filter resolution, run annotations, thread count, and
//! the resource-profile config. No I/O — storage/source/sink construction stays in
//! the `cli::meta` handler (mirrors how `cli::gwas` keeps the runner call in the
//! handler while `commands::gwas` builds the config).

use std::error::Error;
use std::time::Duration;

use empiroar_runtime::resource_profile::ResourceProfileConfig;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;

use crate::cli::args::MetaArgs;
use crate::cli::common::{parse_chromosomes_from_opt, resolve_phenotype_filter};
use crate::gwas::meta::{
    all_meta_method_descriptors, lookup_meta_method_descriptor, CohortAdmission,
    MetaMethodDescriptor,
};

/// Arg-derived inputs for an `empiroar meta` replay, resolved and validated up
/// front so the handler only performs I/O orchestration.
#[derive(Debug)]
pub(crate) struct MetaReplayConfig {
    pub method: MetaMethodDescriptor,
    pub target_chromosomes: Vec<String>,
    pub phenotypes: Vec<String>,
    pub annotations: RunAnnotations,
    pub resource_profile: ResourceProfileConfig,
    // Echoed through from args for the handler's storage/source/sink wiring.
    pub gwas_output: String,
    pub output: String,
    pub cohorts: Option<Vec<String>>,
    pub working_dir: String,
    pub min_cohorts: usize,
    pub min_cohort_mcc: u32,
    pub cohort_admission: CohortAdmission,
    pub regression_types: empiroar_gwas::meta::RegressionAllowlist,
    pub require_all_cohorts: bool,
    pub allow_missing_headline_columns: bool,
    pub write_mode: WriteMode,
    pub compaction_workers: usize,
    /// Staging writer threads, derived from `--threads`. Not a CLI flag.
    pub writer_pool: usize,
    /// Derived drive caps. Not a CLI flag.
    pub replay: empiroar_gwas::meta::ReplaySchedule,
}

pub(crate) fn meta_config_from_args(
    a: MetaArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<MetaReplayConfig, Box<dyn Error>> {
    let method = lookup_method_descriptor(&a.meta_method)?;

    let target_chromosomes = parse_chromosomes_from_opt(a.target_chromosomes.clone())?;
    let phenotypes =
        resolve_phenotype_filter(a.phenotypes.as_deref(), a.phenotype_list.as_deref())?
            .unwrap_or_default();
    let annotations = RunAnnotations::try_from(&a.annotations)?;

    let resource_profile = ResourceProfileConfig {
        enabled: a.resource_profile,
        interval: Duration::from_secs_f64(if a.resource_profile_interval > 0.0 {
            a.resource_profile_interval.max(0.1)
        } else {
            10.0
        }),
        output_timeseries_path: a.resource_profile_output_timeseries.clone(),
    };

    let cohort_admission = CohortAdmission::new(a.min_mcc, a.min_mac);
    let regression_types = empiroar_gwas::meta::RegressionAllowlist::parse(&a.regression_types)?;
    let threads = crate::cli::common::effective_thread_count(threads);

    Ok(MetaReplayConfig {
        method,
        target_chromosomes,
        phenotypes,
        annotations,
        resource_profile,
        gwas_output: a.gwas_output,
        output: a.output,
        cohorts: a.cohorts,
        working_dir: a.working_dir,
        min_cohorts: a.min_cohorts,
        min_cohort_mcc: a.min_cohort_mcc,
        cohort_admission,
        regression_types,
        require_all_cohorts: a.require_all_cohorts,
        allow_missing_headline_columns: a.allow_missing_headline_columns,
        write_mode: a.write_mode,
        // An omitted `--compaction-workers` is the clap default 2 and is not
        // an operator choice; the replay raises it with `--threads`. An
        // explicit flag, including an explicit 2, wins.
        compaction_workers: empiroar_gwas::meta::replay_compaction_workers(
            threads,
            a.compaction_workers,
            a.occurrences.contains("compaction_workers"),
        ),
        writer_pool: empiroar_gwas::meta::replay_writer_pool(threads),
        replay: empiroar_gwas::meta::ReplaySchedule::from_threads(threads),
    })
}

fn lookup_method_descriptor(id: &str) -> Result<MetaMethodDescriptor, Box<dyn Error>> {
    lookup_meta_method_descriptor(id).ok_or_else(|| -> Box<dyn Error> {
        let known: Vec<&str> = all_meta_method_descriptors()
            .iter()
            .map(|m| m.method_id)
            .collect();
        format!(
            "unknown --meta-method '{}'; known methods: [{}]",
            id,
            known.join(", ")
        )
        .into()
    })
}

#[cfg(test)]
mod tests {
    use super::meta_config_from_args;
    use crate::cli::args::MetaArgs;

    fn test_threads() -> empiroar_settings::Sourced<u32> {
        empiroar_settings::Sourced {
            value: 1,
            source: empiroar_settings::Source::Default,
        }
    }

    fn meta_args() -> MetaArgs {
        MetaArgs {
            gwas_output: "gwas_out".into(),
            output: "out".into(),
            cohorts: None,
            meta_method: "IVW_FE".into(),
            min_cohorts: 2,
            require_all_cohorts: false,
            min_cohort_mcc: 5,
            min_mcc: 0,
            min_mac: 100,
            regression_types: crate::cli::embed_defaults::META_REGRESSION_TYPES.to_string(),
            allow_missing_headline_columns: false,
            compaction_workers: 2,
            target_chromosomes: None,
            phenotypes: None,
            phenotype_list: None,
            working_dir: "/tmp/empiroar/meta".into(),
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            annotations: crate::cli::args::RunAnnotationArgs::default(),
            resource_profile: false,
            resource_profile_interval: 10.0,
            resource_profile_output_timeseries: None,
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }

    #[test]
    fn meta_config_builds_admission_from_mcc_and_mac() {
        let mut args = meta_args();
        args.min_mcc = 5;
        args.min_mac = 40;
        let config = meta_config_from_args(args, &test_threads()).expect("config");
        assert_eq!(config.cohort_admission.min_mcc(), 5);
        assert_eq!(config.cohort_admission.min_mac(), 40);
    }

    #[test]
    fn an_unknown_regression_type_is_a_startup_error() {
        let mut args = meta_args();
        args.regression_types = "ScoreTest,NotAType".into();
        let error = meta_config_from_args(args, &test_threads()).expect_err("unknown label");
        let message = error.to_string();
        assert!(message.contains("NotAType"), "{message}");
        assert!(message.contains("FisherExact"), "{message}");
    }

    #[test]
    fn the_default_list_excludes_fisher_exact() {
        let config = meta_config_from_args(meta_args(), &test_threads()).expect("config");
        assert!(!config
            .regression_types
            .admits(&empiroar_gwas::entities::RegressionType::FisherExact));
        assert!(config
            .regression_types
            .admits(&empiroar_gwas::entities::RegressionType::ScoreTest));
        assert!(!config
            .regression_types
            .admits(&empiroar_gwas::entities::RegressionType::None));
    }
}
