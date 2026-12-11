use crate::cli::args::GwasArgs;
use empiroar_identity::phenotype_io::read_phenotype_ids_from_file;
use log::info;
use std::collections::HashMap;
use std::error::Error;

use crate::cli::common::{parse_case_count_gate, validate_trait_type_for_case_count_gate};
use empiroar_gwas::binary_correction::{BinaryCorrection, CorrectionInvocation};
use empiroar_gwas::run::{
    resolve_min_effective_mac_filter, GwasConfig, PhenotypeSlicing, VariantQcCliPolicy,
};
use empiroar_gwas::{loco_offset_repo, FeScoreRowMode, PhenotypePlan};
use empiroar_identity::sample_set_config::parse_cli_sample_set_overrides;

/// Raw `--variant-list`. The report classifies a file path versus an inline
/// list before the value is stored or logged.
pub(crate) fn variant_list_source(a: &GwasArgs) -> Option<String> {
    a.variant_list.clone()
}

fn build_variant_qc_cli_policy(a: &GwasArgs) -> Result<VariantQcCliPolicy, Box<dyn Error>> {
    crate::cli::variant_qc_args::variant_qc_cli_policy(
        &a.variant_qc,
        a.variant_list.as_deref(),
        &a.variant_qc_overrides,
    )
}

/// Refuse `--phenotype-batch-size` with `--memory-budget`. Clap refuses the
/// pair on a command line; this refuses it in args built in code (Python),
/// before the run log opens or any file is read.
pub(crate) fn refuse_width_with_budget(a: &GwasArgs) -> Result<(), Box<dyn Error>> {
    if a.phenotype_batch_size.is_some() && a.memory_budget.is_some() {
        return Err("--memory-budget and --phenotype-batch-size are exclusive; pass one".into());
    }
    Ok(())
}

pub(crate) fn gwas_config_from_args(
    a: GwasArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<GwasConfig, Box<dyn Error>> {
    // Before any file is read; the dispatch log refuses the same pair before
    // it opens.
    refuse_width_with_budget(&a)?;
    let annotations = empiroar_runtime::run_metadata::RunAnnotations::try_from(&a.annotations)?;
    // The resolved budget is the mapping's single source of parallelism:
    // whatever tier supplied it (explicit flag, env, YAML, default), the
    // domain runs with the same count the global pool was sized with.
    let num_threads = crate::cli::common::effective_thread_count(threads);

    let phenotypes_from_file: Vec<String> = if let Some(ref list_path) = a.phenotype_list {
        read_phenotype_ids_from_file(list_path).map_err(|e| {
            format!(
                "Failed to read --phenotype-list file '{}': {}",
                list_path, e
            )
        })?
    } else {
        Vec::new()
    };

    let phenotype_filter: Option<Vec<String>> = a
        .phenotypes
        .as_ref()
        .map(|s| s.split(',').map(|s| s.trim().to_string()).collect())
        .or({
            if phenotypes_from_file.is_empty() {
                None
            } else {
                Some(phenotypes_from_file)
            }
        });

    let block_size = a.block_size;
    let phenotype_slicing = match a.memory_budget {
        Some(budget) => PhenotypeSlicing::Budget(budget),
        None => PhenotypeSlicing::width(
            empiroar_core::PhenotypeBatchPlan::parse_requested(a.phenotype_batch_size)
                .map_err(|error| error.to_string())?,
        ),
    };
    let firth_threshold = a.firth_threshold;
    let firth_sparse_mac_threshold = a.firth_sparse_mac_threshold;

    let mut loco_root_overrides = HashMap::new();
    for value in &a.loco_root_override {
        if let Some((sample_set_id, path)) = value.split_once('=') {
            loco_root_overrides.insert(sample_set_id.to_string(), path.to_string());
        } else {
            return Err(format!(
                "Invalid --loco-root-override format: '{}'. Expected: sample_set_id=/path",
                value
            )
            .into());
        }
    }

    let mut loco_root_config = loco_offset_repo::LocoRootConfig::new();
    if let Some(global_path) = a.loco_root.clone() {
        loco_root_config = loco_root_config.with_global_default(global_path);
    }
    for (sample_set_id, path) in loco_root_overrides {
        loco_root_config = loco_root_config.add_override(sample_set_id, path);
    }

    let (min_effective_mac_filter, _) =
        resolve_min_effective_mac_filter(a.min_effective_mac_filter);
    let max_effective_mac_filter = a.max_effective_mac_filter;
    if let (Some(min_effective_mac), Some(max_effective_mac)) =
        (min_effective_mac_filter, max_effective_mac_filter)
    {
        if min_effective_mac > max_effective_mac {
            return Err(format!(
                "min_effective_mac_filter ({}) exceeds max_effective_mac_filter ({})",
                min_effective_mac, max_effective_mac
            )
            .into());
        }
    }

    let fe_score_row_mode = if a.always_fisher_exact {
        FeScoreRowMode::Always
    } else {
        FeScoreRowMode::Off
    };

    let trait_type = a.trait_type.clone();
    let case_count_gate = parse_case_count_gate(
        a.min_case_count,
        &a.min_case_count_override,
        a.min_control_count,
        &a.min_control_count_override,
    )?;
    let quantitative_sample_floor =
        empiroar_core::phenotype::QuantitativeSampleFloor::try_from_flag(a.min_qt_samples)?;
    // Reject before any repository opens, and before the correction check so an
    // unknown trait is not reported as a missing SPA covariate file.
    validate_trait_type_for_case_count_gate(trait_type.as_deref(), &case_count_gate)?;
    // `--variant-covariates` alone counts: those dosages become design columns.
    // `--covariates` does not. That flag only names columns inside `--covariate-data`.
    let has_covariates =
        a.covariate_data.is_some() || !variant_covariate_ids(&a.variant_covariates).is_empty();
    let binary_correction = binary_correction(a.binary_correction);
    CorrectionInvocation {
        correction: binary_correction,
        trait_type: a.trait_type.as_deref(),
        firth_threshold: a.firth_threshold,
        spa_pthresh: a.spa_pthresh,
        has_covariates,
    }
    .validate()
    .map_err(|err| err.to_string())?;
    let spa_z_threshold = empiroar_gwas::z_threshold_from_pvalue(a.spa_pthresh);

    let sample_set_config_file = a.sample_set_config.clone();
    // Validate `--sample-set` values eagerly here so the config builder
    // reports the same errors the GWAS path reports; the
    // typed configs themselves are built later via the shared resolver.
    let _ = parse_cli_sample_set_overrides(&a.sample_set)?;
    let cli_sample_sets: Vec<String> = a.sample_set.clone();

    let covariate_list: Option<Vec<String>> = a.covariates.as_ref().map(|s| {
        s.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });

    let genetic_data_path = a.genetic_data.clone();
    let phenotype_data_path = a.phenotype_data.clone();
    let covariate_data_path = a.covariate_data.clone();
    let output_path = a.output.clone();

    let write_mode = a.write_mode;

    // The raw argument. Prepare resolves it once through
    // `SampleSetAllowlists` and splits regional intervals from that same
    // resolution. Parsing here would be a second read of a file list.
    let variant_list = a.variant_list.clone();
    let regional_analyses = Vec::new();
    let variant_list_sources = Vec::new();

    let chromosomes = crate::cli::common::parse_chromosomes_from_opt(a.target_chromosomes.clone())?;
    let working_dir = a.working_dir.clone();

    let consistent_test_type_across_sample_sets = a.consistent_test_type_across_sample_sets;

    let consistent_test_type_mcc_threshold = a.consistent_test_type_mcc;

    let consistent_test_type_mac_threshold = a.consistent_test_type_mac;

    let consistent_test_type_p_threshold = a
        .consistent_test_type_p_threshold
        .unwrap_or(firth_threshold);

    let resource_profile_enabled = a.resource_profile;
    let resource_profile_interval_seconds =
        crate::cli::common::clamped_resource_profile_interval(a.resource_profile_interval);
    let resource_profile_output_timeseries = a.resource_profile_output_timeseries.clone();

    let sample_id_column = a.sample_id_column.clone();

    let variant_qc_cli_policy = build_variant_qc_cli_policy(&a)?;
    if !variant_qc_cli_policy.is_empty() {
        info!(
            "Variant QC filter policy configured: {} per-sample-set override(s)",
            variant_qc_cli_policy.sample_set_overrides.len()
        );
    }

    // `gwas::run` loads the `--variant-covariates` dosages after this config
    // returns; the SPA covariate check above already counted them.

    // Config-boundary validation: reject phenotype ids that would
    // corrupt the Hive partition layout before any compute starts. This is an
    // early fail-fast for the explicit `--phenotypes` case; the authoritative
    // check (covering the auto-discovery path and config-file sample sets) runs
    // on the resolved ids in `empiroar_gwas::run`. `build_partition_segment`
    // enforces the writer's exact rule (charset + reserved-sentinel rejection).
    if let Some(ref phenotypes) = phenotype_filter {
        for phenotype_id in phenotypes {
            empiroar_storage::partition_encoding::build_partition_segment(
                empiroar_storage::partition_columns::PHENOTYPE_ID,
                phenotype_id,
            )
            .map_err(|e| format!("Invalid phenotype id '{phenotype_id}': {e}"))?;
        }
    }

    Ok(GwasConfig {
        genetic_data_path,
        phenotype_data_path,
        covariate_data_path,
        output_path,
        num_threads,
        phenotype_plan: PhenotypePlan::from_requested(phenotype_filter),
        block_size,
        phenotype_slicing,
        variant_list,
        variant_list_sources,
        loco_root_config,
        firth_threshold,
        firth_sparse_mac_threshold,
        sample_set_config_file,
        cli_sample_sets,
        min_cell_count_threshold: a.fet_min_cell_count,
        chromosomes,
        regional_analyses,
        covariate_list,
        trait_type,
        write_mode,
        annotations,
        working_dir,
        consistent_test_type_across_sample_sets,
        consistent_test_type_mcc_threshold,
        consistent_test_type_mac_threshold,
        consistent_test_type_p_threshold,
        consistent_test_type_trigger_mcc: a.consistent_test_type_trigger_mcc,
        fe_score_row_mode,
        binary_correction,
        covariate_preflight_auto_remediate: a.covariate_preflight_auto_remediate,
        allow_missing_covariates: a.allow_missing_covariates,
        allow_missing_loco_offsets: a.allow_missing_loco_offsets,
        spa_pthresh: a.spa_pthresh,
        spa_z_threshold,
        fet_max_mac: a.fet_max_mac,
        fet_max_emcc: a.fet_max_emcc,
        common_carrier_threshold: a.common_carrier_threshold,
        min_effective_mac_filter,
        max_effective_mac_filter,
        resource_profile_enabled,
        resource_profile_interval_seconds,
        resource_profile_output_timeseries,
        sample_id_column,
        variant_qc_cli_policy,
        num_compaction_workers: a.num_compaction_workers,
        meta_output_dir: a.meta_output_dir.clone(),
        meta_method: a.meta_method.clone(),
        meta_min_cohorts: a.meta_min_cohorts,
        meta_min_cohort_mcc: a.meta_min_cohort_mcc,
        meta_cohort_admission: empiroar_gwas::meta::CohortAdmission::new(
            a.meta_min_mcc,
            a.meta_min_mac,
        ),
        meta_regression_types: empiroar_gwas::meta::RegressionAllowlist::parse(
            &a.meta_regression_types,
        )?,
        meta_require_all_cohorts: a.meta_require_all_cohorts,
        // The sink clamps 0 to 1. Store that count so both reports match the pool.
        meta_compaction_workers: a.meta_compaction_workers.max(1),
        conditioning_covariates: Vec::new(),
        return_results_in_memory: false,
        output_schema: a
            .output_schema
            .as_deref()
            .map(|names| {
                if a.output_schema_allow_partial {
                    empiroar_gwas::GwasOutputSchema::try_from_names_allowing_partial(names)
                } else {
                    empiroar_gwas::GwasOutputSchema::try_from_names(names)
                }
            })
            .transpose()?
            .unwrap_or_default(),
        prefetch_depth: a.prefetch_depth,
        prefetch_read_concurrency: a.prefetch_read_concurrency,
        case_count_gate,
        quantitative_sample_floor,
    })
}

fn binary_correction(choice: crate::cli::args::BinaryCorrection) -> BinaryCorrection {
    match choice {
        crate::cli::args::BinaryCorrection::Firth => BinaryCorrection::Firth,
        crate::cli::args::BinaryCorrection::Spa => BinaryCorrection::Spa,
        crate::cli::args::BinaryCorrection::None => BinaryCorrection::None,
    }
}

/// Stepwise rounds replace `conditioning_covariates` with the selected leads,
/// so fixed variant covariates would be dropped without a word.
fn reject_fixed_variant_covariates(command: &str, values: &[String]) -> Result<(), Box<dyn Error>> {
    if variant_covariate_ids(values).is_empty() {
        return Ok(());
    }
    Err(format!(
        "--variant-covariates is not supported by {command}: each round conditions on the \
         leads it selects. Use `gwas --variant-covariates` for fixed conditioning variants."
    )
    .into())
}

/// `--variant-covariates` values, repeatable and comma-separated, trimmed,
/// with empty entries dropped. The SPA covariate check and the dosage load
/// both read this list.
pub(crate) fn variant_covariate_ids(values: &[String]) -> Vec<String> {
    values
        .iter()
        .flat_map(|value| value.split(','))
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .collect()
}

/// Load `--variant-covariates` dosages onto a config whose correction is
/// already selected and validated. `gwas::run` calls this so Python dispatch
/// and the CLI share one genotype open, and so [`gwas_config_from_args`] can
/// return without a dataset.
pub(crate) fn load_variant_covariate_dosages(
    config: &mut GwasConfig,
    variant_ids: &[String],
) -> Result<(), Box<dyn Error>> {
    if variant_ids.is_empty() {
        return Ok(());
    }
    info!(
        "Conditioning association tests on {} fixed variant covariate(s): {}",
        variant_ids.len(),
        variant_ids.join(", ")
    );
    config.conditioning_covariates =
        empiroar_gwas::conditional::conditioning_covariates_from_variant_ids(
            &config.genetic_data_path,
            variant_ids,
        )?;
    Ok(())
}

#[cfg(test)]
mod boundary_validation_tests {
    use super::gwas_config_from_args;
    use crate::cli::args::GwasArgs;

    /// An explicit-tier resolved thread budget, like an entry-point
    /// preflight would resolve.
    fn budget(count: u32) -> empiroar_settings::Sourced<u32> {
        empiroar_settings::Sourced::new(count, empiroar_settings::Source::Explicit)
    }

    fn args_with_phenotypes(phenotypes: &str) -> GwasArgs {
        let mut a = GwasArgs::with_required_paths("/tmp/g", "/tmp/p", "/tmp/out");
        a.phenotypes = Some(phenotypes.to_string());
        a
    }

    #[test]
    fn rejects_phenotype_id_with_disallowed_char() {
        let err = gwas_config_from_args(args_with_phenotypes("pheno/id"), &budget(1))
            .expect_err("phenotype_id with '/' must be rejected at the config boundary");
        let msg = err.to_string();
        assert!(
            msg.contains("pheno/id"),
            "error should name the offending value, got: {msg}"
        );
    }

    #[test]
    fn accepts_clean_phenotype_ids() {
        let cfg = gwas_config_from_args(args_with_phenotypes("pheno_1,pheno_2"), &budget(1))
            .expect("clean phenotype ids must be accepted");
        let requested = cfg
            .phenotype_plan
            .requested()
            .expect("phenotypes were requested");
        assert_eq!(requested, &["pheno_1".to_string(), "pheno_2".to_string()]);
    }

    #[test]
    fn rejects_invalid_run_id() {
        let mut a = GwasArgs::with_required_paths("/tmp/g", "/tmp/p", "/tmp/out");
        a.annotations.run_id = Some("a/b".to_string());
        let err = gwas_config_from_args(a, &budget(1))
            .expect_err("run id with '/' must be rejected at the config boundary");
        let msg = err.to_string();
        assert!(
            msg.contains("run id") || msg.contains("path segment"),
            "error should describe the invalid run id, got: {msg}"
        );
    }

    #[test]
    fn accepts_override_run_id() {
        let mut a = GwasArgs::with_required_paths("/tmp/g", "/tmp/p", "/tmp/out");
        a.annotations.run_id = Some("bmi-v3".to_string());
        let cfg =
            gwas_config_from_args(a, &budget(1)).expect("filesystem-safe run id must be accepted");
        assert_eq!(
            cfg.annotations.run_id.as_ref().map(|id| id.as_str()),
            Some("bmi-v3")
        );
    }

    #[test]
    fn maps_meta_row_gates_onto_cohort_admission() {
        let mut a = GwasArgs::with_required_paths("/tmp/g", "/tmp/p", "/tmp/out");
        a.meta_min_mcc = 5;
        a.meta_min_mac = 40;
        let cfg = gwas_config_from_args(a, &budget(1)).expect("config");
        assert_eq!(cfg.meta_cohort_admission.min_mcc(), 5);
        assert_eq!(cfg.meta_cohort_admission.min_mac(), 40);
    }

    #[test]
    fn omitted_meta_regression_types_exclude_fisher_exact() {
        let a = GwasArgs::with_required_paths("/tmp/g", "/tmp/p", "/tmp/out");
        let cfg = gwas_config_from_args(a, &budget(1)).expect("config");
        assert!(!cfg
            .meta_regression_types
            .admits(&empiroar_gwas::entities::RegressionType::FisherExact));
        assert!(cfg
            .meta_regression_types
            .admits(&empiroar_gwas::entities::RegressionType::ScoreTest));
        assert!(!cfg
            .meta_regression_types
            .admits(&empiroar_gwas::entities::RegressionType::None));
    }

    #[test]
    fn an_unknown_meta_regression_type_is_a_startup_error() {
        let mut a = GwasArgs::with_required_paths("/tmp/g", "/tmp/p", "/tmp/out");
        a.meta_regression_types = "ScoreTest,NotAType".into();
        let error = gwas_config_from_args(a, &budget(1)).expect_err("unknown label");
        let message = error.to_string();
        assert!(message.contains("NotAType"), "{message}");
        assert!(message.contains("FisherExact"), "{message}");
    }
}

#[cfg(test)]
mod conditional_loci_run_id {
    use super::*;
    use crate::cli::args::GwasConditionalLociArgs;

    /// An explicit-tier resolved thread budget for the loci mapping.
    fn budget(count: u32) -> empiroar_settings::Sourced<u32> {
        empiroar_settings::Sourced::new(count, empiroar_settings::Source::Explicit)
    }

    fn loci_args(run_id: Option<&str>, sample_set_config: &str) -> GwasConditionalLociArgs {
        let mut gwas = GwasArgs::with_required_paths("/tmp/g", "/tmp/p", "/tmp/out");
        gwas.phenotypes = Some("bmi".to_string());
        gwas.sample_set_config = Some(sample_set_config.to_string());
        gwas.annotations.run_id = run_id.map(str::to_string);
        gwas.annotations.description = Some("loci screen".to_string());
        GwasConditionalLociArgs {
            gwas,
            gwas_output: "/tmp/gwas-out".to_string(),
            locus_strategy: "fixed-merge".to_string(),
            buffer_bp: 500_000,
            extend_gap_bp: 500_000,
            max_locus_span_bp: 10_000_000,
            locus_p_threshold: 5e-8,
            p_stop_threshold: 5e-8,
            max_rounds: 2,
            label_ld: false,
            region_label: None,
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }

    #[test]
    fn conditional_loci_keeps_flattened_run_id_on_annotations() {
        let dir = std::env::temp_dir().join(format!("empiroar-loci-run-id-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tempdir");
        let samples = dir.join("samples.txt");
        std::fs::write(&samples, "s1\n").expect("sample file");
        let config_path = dir.join("sets.jsonl");
        std::fs::write(
            &config_path,
            format!(
                "{{\"sample_set_id\":\"cohortA\",\"sample_set_ids\":\"{}\"}}\n",
                samples.display()
            ),
        )
        .expect("sample-set config");
        let cfg = gwas_conditional_loci_config_from_args(
            loci_args(Some("loci-cohort-1"), config_path.to_str().unwrap()),
            &budget(1),
        )
        .expect("filesystem-safe --run-id must survive the loci config boundary");
        assert_eq!(
            cfg.base.annotations.run_id.as_ref().map(|id| id.as_str()),
            Some("loci-cohort-1")
        );
        assert_eq!(
            cfg.base.annotations.description.as_deref(),
            Some("loci screen")
        );
        assert_eq!(cfg.sample_set_id, "cohortA");
    }

    #[test]
    fn conditional_loci_rejects_unsafe_run_id_before_discovery() {
        let err = gwas_conditional_loci_config_from_args(
            loci_args(Some("../escape"), "/unused"),
            &budget(1),
        )
        .expect_err("a path-escaping --run-id must fail before discovery");
        let msg = err.to_string();
        assert!(
            msg.contains("run id") || msg.contains("path segment"),
            "error should describe the invalid run id, got: {msg}"
        );
    }
}

pub(crate) fn gwas_conditional_config_from_args(
    a: crate::cli::args::GwasConditionalArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_gwas::ConditionalGwasConfig, Box<dyn Error>> {
    use empiroar_gwas::{ConditionalGwasConfig, ConditionalRegionSpec};

    reject_fixed_variant_covariates("gwas-conditional", &a.gwas.variant_covariates)?;
    let base = gwas_config_from_args(a.gwas.clone(), threads)?;

    // Conditional analysis keys lead selection, summary assembly, and output
    // naming on `variant_id` alone, so it must resolve to a single phenotype and
    // a single sample set. Reject the statically detectable multi-target cases
    // up front (before any region GWAS runs); the runner enforces the same
    // constraint at round 0 for cases only knowable after phenotype resolution
    // (e.g. an unfiltered config that resolves to many phenotype columns).
    if let Some(requested) = base.phenotype_plan.requested() {
        if requested.len() > 1 {
            return Err(format!(
                "conditional analysis requires a single phenotype, but {} were requested: {}. \
                 Pass exactly one via --phenotypes.",
                requested.len(),
                requested.join(", ")
            )
            .into());
        }
    }
    let resolved_sample_sets = empiroar_identity::sample_set_config::resolve_sample_set_configs(
        base.sample_set_config_file.as_deref(),
        &base.cli_sample_sets,
    )?;
    if resolved_sample_sets.len() > 1 {
        return Err(format!(
            "conditional analysis requires a single sample set, but {} were configured: {}. \
             Configure exactly one sample set.",
            resolved_sample_sets.len(),
            resolved_sample_sets
                .iter()
                .map(|c| c.sample_set_id.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
        .into());
    }

    let mut regions: Vec<ConditionalRegionSpec> = Vec::new();
    if let Some(ref region_str) = a.region {
        for interval in empiroar_identity::variant_utils::parse_regional_analyses(region_str)? {
            regions.push(ConditionalRegionSpec::Interval(interval));
        }
    }
    if let Some(ref anchors) = a.anchor_variant {
        for anchor in anchors.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            regions.push(ConditionalRegionSpec::AnchorWindow {
                anchor_variant: anchor.to_string(),
                flank_bp: a.flank_bp,
            });
        }
    }
    if regions.is_empty() {
        return Err(
            "conditional analysis requires at least one --region or --anchor-variant".into(),
        );
    }

    let variants_of_interest: Vec<String> = a
        .variants_of_interest
        .as_deref()
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    Ok(ConditionalGwasConfig {
        base,
        regions,
        p_stop_threshold: a.p_stop_threshold,
        max_rounds: a.max_rounds,
        emit_per_round: a.emit_per_round,
        emit_per_round_parquet: a.emit_per_round_parquet,
        label_ld: a.label_ld,
        output_dir: a.gwas.output.clone(),
        region_label: a.region_label.clone(),
        variants_of_interest,
    })
}

pub(crate) fn gwas_conditional_loci_config_from_args(
    a: crate::cli::args::GwasConditionalLociArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_gwas::ConditionalLociConfig, Box<dyn Error>> {
    use empiroar_gwas::{ConditionalLociConfig, LocusStrategy};

    reject_fixed_variant_covariates("gwas-conditional-loci", &a.gwas.variant_covariates)?;
    let base = gwas_config_from_args(a.gwas.clone(), threads)?;

    // Conditional-loci analysis keys discovery, lead selection, summary
    // assembly, and output naming on a single (sample_set, phenotype) target.
    // Reject the statically detectable multi-target cases up front, mirroring
    // `gwas_conditional_config_from_args`.
    let phenotype_id = match base.phenotype_plan.requested() {
        Some(requested) if requested.len() == 1 => requested[0].clone(),
        Some(requested) if requested.len() > 1 => {
            return Err(format!(
                "conditional-loci analysis requires a single phenotype, but {} were requested: {}. \
                 Pass exactly one via --phenotypes.",
                requested.len(),
                requested.join(", ")
            )
            .into());
        }
        _ => {
            return Err(
                "conditional-loci analysis requires exactly one phenotype; pass it via --phenotypes"
                    .into(),
            );
        }
    };

    let resolved_sample_sets = empiroar_identity::sample_set_config::resolve_sample_set_configs(
        base.sample_set_config_file.as_deref(),
        &base.cli_sample_sets,
    )?;
    if resolved_sample_sets.len() != 1 {
        return Err(format!(
            "conditional-loci analysis requires a single sample set, but {} were configured. \
             Configure exactly one sample set.",
            resolved_sample_sets.len()
        )
        .into());
    }
    let sample_set_id = resolved_sample_sets[0].sample_set_id.clone();

    let strategy = LocusStrategy::parse(&a.locus_strategy)?;

    // Discovery + conditioning are scoped to the base config's target
    // chromosomes when set (empty = whole genome).
    let target_chromosomes = base.chromosomes.clone();

    Ok(ConditionalLociConfig {
        base,
        gwas_output: a.gwas_output.clone(),
        sample_set_id,
        phenotype_id,
        target_chromosomes,
        strategy,
        buffer_bp: a.buffer_bp,
        extend_gap_bp: a.extend_gap_bp,
        max_locus_span_bp: a.max_locus_span_bp,
        locus_p_threshold: a.locus_p_threshold,
        p_stop_threshold: a.p_stop_threshold,
        max_rounds: a.max_rounds,
        label_ld: a.label_ld,
        region_label: a.region_label.clone(),
        output_dir: a.gwas.output.clone(),
    })
}
