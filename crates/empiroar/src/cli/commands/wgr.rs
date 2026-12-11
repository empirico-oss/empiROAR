use crate::cli::args::WgrArgs;
use crate::cli::common::{
    clamped_resource_profile_interval, parse_case_count_gate, parse_chromosomes_from_opt,
    validate_trait_type_for_case_count_gate,
};
use std::error::Error;
use std::str::FromStr;

use empiroar_identity::phenotype_io::read_phenotype_ids_from_file;
use empiroar_identity::sample_set_config::parse_cli_sample_set_overrides;
use empiroar_variant_ops::VariantQcCliPolicy;
use log::info;

use empiroar_core::phenotype::CaseCountGate;
use empiroar_wgr::run::SimpleWgrConfig;

/// Parsed WGR config plus the case-count gate. The gate is not a field of
/// [`SimpleWgrConfig`]; `run_wgr` stays on the off gate for other callers.
#[derive(Debug)]
pub(crate) struct WgrConfigFromArgs {
    pub config: SimpleWgrConfig,
    pub case_count_gate: CaseCountGate,
}

fn build_variant_qc_cli_policy(a: &WgrArgs) -> Result<VariantQcCliPolicy, Box<dyn Error>> {
    crate::cli::variant_qc_args::variant_qc_cli_policy(
        &a.variant_qc,
        a.variant_list.as_deref(),
        &a.variant_qc_overrides,
    )
}

/// `--variant-list` is every cohort's default per-cohort list, and a
/// per-cohort list replaces `--variants` rather than intersecting it. With
/// both set, `--variants` would be dropped for every cohort. A blank value is
/// unset here so the variant-QC policy can report an empty `--variant-list`
/// itself, and because `WgrCohortPlan` ignores a blank `--variants`.
fn reject_variants_with_variant_list(a: &WgrArgs) -> Result<(), Box<dyn Error>> {
    let is_set = |value: &Option<String>| value.as_deref().is_some_and(|s| !s.trim().is_empty());
    if is_set(&a.variants) && is_set(&a.variant_list) {
        return Err(
            "--variants cannot be combined with --variant-list: --variant-list is the \
             default per-cohort list, and a per-cohort list replaces --variants rather than \
             intersecting it. Drop --variants and pass the intersection as --variant-list, \
             or, when it differs by cohort (for example an ld-prune root), as \
             --variant-list-override ID=<list> for each cohort"
                .into(),
        );
    }
    Ok(())
}

pub(crate) fn wgr_config_from_args(
    a: WgrArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<WgrConfigFromArgs, Box<dyn Error>> {
    // Needs only the argument values, so it runs before the phenotype list is read.
    reject_variants_with_variant_list(&a)?;
    let annotations = empiroar_runtime::run_metadata::RunAnnotations::try_from(&a.annotations)?;
    let genetic_data_path = a.genetic_data.clone();
    let phenotype_data_path = a.phenotype_data.clone();
    let covariate_data_path = a.covariate_data.clone();
    let output_path = a.output.clone();

    let num_threads = crate::cli::common::effective_thread_count(threads);
    info!("Parsed num_threads = {}", num_threads);

    let chromosomes = parse_chromosomes_from_opt(a.target_chromosomes.clone())?;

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

    crate::cli::validate::validate_wgr_phenotypes(
        a.phenotypes
            .as_deref()
            .map(|phenotypes| {
                phenotypes
                    .split(',')
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .as_deref()
            .unwrap_or_default(),
        a.phenotype_list.as_deref(),
    )?;

    let target_phenotypes: Vec<String> = if let Some(ref phenos_str) = a.phenotypes {
        phenos_str
            .split(',')
            .map(|s| s.trim().to_string())
            .collect()
    } else if !phenotypes_from_file.is_empty() {
        phenotypes_from_file
    } else {
        unreachable!("shared phenotype validation rejects this state")
    };

    let block_size = a.block_size;
    let prefetch_depth = a.prefetch_depth;
    let phenotype_batch_size =
        empiroar_core::PhenotypeBatchPlan::parse_requested(a.phenotype_batch_size)
            .map_err(|error| error.to_string())?;
    // Reject before any repository opens. A subset of traits is expressed by
    // passing fewer phenotypes, not by combining the two flags.
    if a.low_mem && phenotype_batch_size.is_some() {
        return Err("--low-mem cannot be combined with --phenotype-batch-size".into());
    }
    if a.low_mem && a.enable_level0_caching {
        return Err("--low-mem cannot be combined with --enable-level0-caching".into());
    }
    if a.low_mem && empiroar_storage::is_remote(&a.output) {
        return Err("--low-mem spill requires a local output directory".into());
    }
    let level0_schedule = if a.low_mem {
        empiroar_wgr::Level0Schedule::LowMem
    } else {
        empiroar_wgr::Level0Schedule::InMemory
    };

    let enable_level0_caching = a.enable_level0_caching;
    let level0_cache_dir = a.level0_cache_dir.clone();
    let force_recompute_level0 = a.force_recompute_level0;

    let trait_type = a.trait_type.clone();
    let case_count_gate = parse_case_count_gate(
        a.min_case_count,
        &a.min_case_count_override,
        a.min_control_count,
        &a.min_control_count_override,
    )?;
    let quantitative_sample_floor =
        empiroar_core::phenotype::QuantitativeSampleFloor::try_from_flag(a.min_qt_samples)?;
    // Reject before any repository opens. Unknown trait types get the standard error.
    validate_trait_type_for_case_count_gate(trait_type.as_deref(), &case_count_gate)?;
    if trait_type.is_none() {
        info!("Trait type: Auto-detection (will determine from data)");
    }

    let covariate_list: Option<Vec<String>> = a.covariates.as_ref().map(|s| {
        s.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });

    let sample_set_id = a.sample_set_id.clone();
    let sample_set_config = a.sample_set_config.clone();
    // Fail a malformed `--sample-set` at the config boundary. The parsed
    // configs are rebuilt later by the shared resolver; only the raw CLI
    // strings are stored here.
    parse_cli_sample_set_overrides(&a.sample_set)?;
    let sample_sets = a.sample_set.clone();
    let variants = a.variants.clone();
    let variant_qc = build_variant_qc_cli_policy(&a)?;

    let write_mode = a.write_mode;

    let gram_strategy = if let Some(ref gs_str) = a.gram_strategy {
        empiroar_wgr::GramStrategy::from_str(gs_str).map_err(|e| format!("{}", e))?
    } else {
        empiroar_wgr::GramStrategy::default()
    };

    let emit_fold_assignments = a.emit_fold_assignments;
    let load_fold_assignments_path = a.load_fold_assignments.clone();

    let resource_profile_enabled = a.resource_profile;
    let resource_profile_interval_seconds =
        clamped_resource_profile_interval(a.resource_profile_interval);
    let resource_profile_output_timeseries = a.resource_profile_output_timeseries.clone();

    let sample_id_column = a.sample_id_column.clone();

    // Config-boundary validation: reject sample_set_id / phenotype ids
    // that would corrupt the Hive partition layout before any compute starts.
    // `build_partition_segment` enforces the writer's exact rule (charset +
    // reserved-sentinel rejection) so the boundary never accepts a value the
    // writer would later reject.
    empiroar_storage::partition_encoding::build_partition_segment(
        empiroar_storage::partition_columns::SAMPLE_SET_ID,
        &sample_set_id,
    )
    .map_err(|e| format!("Invalid sample_set_id '{sample_set_id}': {e}"))?;
    for phenotype_id in &target_phenotypes {
        empiroar_storage::partition_encoding::build_partition_segment(
            empiroar_storage::partition_columns::PHENOTYPE_ID,
            phenotype_id,
        )
        .map_err(|e| format!("Invalid phenotype id '{phenotype_id}': {e}"))?;
    }

    Ok(WgrConfigFromArgs {
        case_count_gate,
        config: SimpleWgrConfig {
            genetic_data_path,
            phenotype_data_path,
            covariate_data_path,
            output_path,
            num_threads,
            target_phenotypes,
            chromosomes,
            block_size,
            prefetch_depth,
            phenotype_batch_size,
            level0_schedule,
            enable_level0_caching,
            level0_cache_dir,
            force_recompute_level0,
            trait_type,
            sample_set_id,
            sample_set_config,
            sample_sets,
            variants,
            variant_qc,
            covariate_list,
            allow_missing_covariates: a.allow_missing_covariates,
            write_mode,
            annotations,
            gram_strategy,
            emit_fold_assignments,
            load_fold_assignments_path,
            resource_profile_enabled,
            resource_profile_interval_seconds,
            resource_profile_output_timeseries,
            sample_id_column,
            quantitative_sample_floor:
                empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(),
        }
        .with_quantitative_sample_floor(quantitative_sample_floor),
    })
}

#[cfg(test)]
mod parameter_report_alignment {
    use std::collections::BTreeSet;

    use clap::{CommandFactory, Parser};

    use super::wgr_config_from_args;
    use crate::cli::args::WgrArgs;
    use crate::cli::commands::report_alignment::assert_alignment;

    #[derive(Parser)]
    struct WgrTestCli {
        #[command(flatten)]
        w: WgrArgs,
    }

    /// Every clap field on `WgrArgs` is a report name or an allowlist entry.
    #[test]
    fn wgr_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
        let argv = [
            "wgr",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "--covariate-data",
            "c.parquet",
            "--output",
            "out",
            "--phenotypes",
            "y1",
        ];
        let parsed = WgrTestCli::try_parse_from(argv).expect("parse");
        let built = wgr_config_from_args(
            parsed.w,
            &empiroar_settings::Sourced::new(1, empiroar_settings::Source::Explicit),
        )
        .expect("config");
        let report = empiroar_wgr::parameter_report(
            &built.config,
            &built.case_count_gate,
            &BTreeSet::new(),
            empiroar_runtime::parameter_report::ParameterSource::Cli,
            false,
        )
        .expect("report");
        let renamed = [
            ("genetic_data", "genotype_file_path"),
            ("phenotype_data", "phenotype_file_path"),
            ("covariate_data", "covariate_file_path"),
            ("output", "output_path"),
            ("block_size", "variants_per_block"),
            ("covariates", "covariate_list"),
            ("phenotypes", "phenotype_list"),
            ("min_case_count_override", "min_case_count_overrides"),
            ("min_control_count_override", "min_control_count_overrides"),
            ("threads", "num_threads"),
        ];
        assert_alignment(
            &WgrTestCli::command(),
            &report,
            &renamed,
            empiroar_wgr::WGR_REPORT_ALLOWLIST,
            empiroar_wgr::WGR_DOCUMENTED_NON_CLAP,
            "WgrArgs",
        );
    }
}

#[cfg(test)]
mod boundary_validation_tests {
    use super::wgr_config_from_args;
    use crate::cli::args::WgrArgs;

    /// An explicit-tier resolved thread budget, like an entry-point
    /// preflight would resolve.
    fn budget(count: u32) -> empiroar_settings::Sourced<u32> {
        empiroar_settings::Sourced::new(count, empiroar_settings::Source::Explicit)
    }

    fn base_args() -> WgrArgs {
        let mut a = WgrArgs::with_required_paths("/tmp/g", "/tmp/p", "/tmp/c", "/tmp/out");
        a.phenotypes = Some("pheno_1".to_string());
        a
    }

    #[test]
    fn rejects_low_mem_remote_output_before_config() {
        let mut a = base_args();
        a.low_mem = true;
        a.output = "gs://bucket/wgr".to_string();
        let err = wgr_config_from_args(a, &budget(1)).expect_err("remote low-mem output");
        assert!(
            err.to_string()
                .contains("--low-mem spill requires a local output directory"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn rejects_sample_set_id_with_disallowed_char() {
        let mut a = base_args();
        a.sample_set_id = "EUR/x".to_string();
        let err = wgr_config_from_args(a, &budget(1))
            .expect_err("sample_set_id with '/' must be rejected at the config boundary");
        let msg = err.to_string();
        assert!(
            msg.contains("EUR/x"),
            "error should name the offending value, got: {msg}"
        );
    }

    #[test]
    fn rejects_phenotype_id_with_disallowed_char() {
        let mut a = base_args();
        a.phenotypes = Some("pheno id".to_string());
        let err = wgr_config_from_args(a, &budget(1))
            .expect_err("phenotype_id with a space must be rejected at the config boundary");
        let msg = err.to_string();
        assert!(
            msg.contains("pheno id"),
            "error should name the offending value, got: {msg}"
        );
    }

    #[test]
    fn accepts_clean_values() {
        let mut a = base_args();
        a.sample_set_id = "EUR".to_string();
        a.phenotypes = Some("pheno_1,pheno_2".to_string());
        let cfg = wgr_config_from_args(a, &budget(1))
            .expect("clean values must be accepted")
            .config;
        assert_eq!(cfg.sample_set_id, "EUR");
        assert_eq!(
            cfg.target_phenotypes,
            vec!["pheno_1".to_string(), "pheno_2".to_string()]
        );
    }

    #[test]
    fn rejects_malformed_sample_set() {
        let mut a = base_args();
        a.sample_set = vec!["EUR".to_string()];
        let err = wgr_config_from_args(a, &budget(1))
            .expect_err("--sample-set without '=' must be rejected at the config boundary");
        let msg = err.to_string();
        assert!(
            msg.contains("Invalid --sample-set format") && msg.contains("EUR"),
            "error should name the malformed override, got: {msg}"
        );
    }

    #[test]
    fn rejects_invalid_run_id() {
        let mut a = base_args();
        a.annotations.run_id = Some("bad/id".to_string());
        a.annotations.description = Some("desc".to_string());
        let err = wgr_config_from_args(a, &budget(1))
            .expect_err("run id with '/' must be rejected at the config boundary");
        let msg = err.to_string();
        assert!(
            msg.contains("run id") || msg.contains("path segment"),
            "error should describe the invalid run id, got: {msg}"
        );
    }

    #[test]
    fn stores_valid_sample_set() {
        let path = std::env::temp_dir().join(format!(
            "empiroar-wgr-sample-set-{}.txt",
            std::process::id()
        ));
        std::fs::write(&path, "S1\n").expect("sample-set file");
        let spec = format!("EUR={}", path.display());
        let mut a = base_args();
        a.sample_set = vec![spec.clone()];
        let cfg = wgr_config_from_args(a, &budget(1))
            .expect("valid --sample-set must be accepted")
            .config;
        assert_eq!(cfg.sample_sets, vec![spec]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn stores_min_mac_filter_and_override() {
        let mut a = base_args();
        a.variant_qc.min_mac = Some(5);
        a.variant_qc_overrides.min_mac_override = vec!["EUR=10".to_string()];
        let cfg = wgr_config_from_args(a, &budget(1))
            .expect("mac filters must be accepted")
            .config;
        assert_eq!(cfg.variant_qc.global_defaults.min_mac, Some(5));
        assert_eq!(
            cfg.variant_qc
                .sample_set_overrides
                .get("EUR")
                .and_then(|qc| qc.min_mac),
            Some(10)
        );
    }

    #[test]
    fn accepts_override_run_id() {
        let mut a = base_args();
        a.annotations.run_id = Some("bmi-v3".to_string());
        let cfg = wgr_config_from_args(a, &budget(1))
            .expect("filesystem-safe run id must be accepted")
            .config;
        assert_eq!(
            cfg.annotations.run_id.as_ref().map(|id| id.as_str()),
            Some("bmi-v3")
        );
    }
}

// --- Setup and Execute ---
