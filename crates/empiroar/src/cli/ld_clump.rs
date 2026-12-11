//! `empiroar ld-clump` CLI wiring.
//!
//! Resolves the p-value source (GWAS parquet or delimited text) and the
//! per-`sample_set_id` LD reference subsets, then drives
//! [`empiroar_ld::ld_clump::run_ld_clump`].

use std::error::Error;

use log::{info, warn};

use super::args::LdClumpArgs;
use super::common::{parse_chromosomes_from_opt, resolve_requested_chromosomes};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::sample_set_config::{
    create_sample_sets_from_configs, read_sample_ids_from_file, resolve_sample_set_configs,
};
use empiroar_identity::sample_utils::SampleIndex;
use empiroar_ld::ld_clump::{
    run_ld_clump, ClumpConfig, ClumpSampleSet, ClumpUnitSummary, DelimitedTextPValueSource,
    PValueSource, ParquetColumns, ParquetPValueSource, TextColumns,
};
use empiroar_ld::parameter_report::{LdClumpResolved, LdProvenance};
use empiroar_ld::run_metadata::{
    LdClumpAnalysisMetadata, LdClumpInputs, LdClumpParameters, LdSampleSubsetProvenance,
    LD_CLUMP_RUN,
};
use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_runtime::run_metadata::{RunAnnotations, RunReport, RunSession};
use empiroar_storage::{WriteMode, WriteModeSupport};

/// The report `execute_ld_clump` logs and stores. Does not open inputs or log.
pub fn parameter_report(
    args: &LdClumpArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let target_chromosomes = parse_chromosomes_from_opt(args.target_chromosomes.clone())?;
    let num_threads = super::common::effective_thread_count(threads);
    let provenance = LdProvenance::from_boundary(
        args.occurrences.clone(),
        if args.from_python {
            ParameterSource::Python
        } else {
            ParameterSource::Cli
        },
        args.threads_explicit,
        num_threads,
    );
    let sample_subset = args
        .include_samples
        .as_deref()
        .map(LdSampleSubsetProvenance::path_only);
    Ok(clump_resolved(args, &target_chromosomes)
        .parameter_report(&provenance, sample_subset.as_ref())?)
}

pub fn run(
    args: &LdClumpArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    execute_ld_clump(args, threads).map(|_| ())
}

/// Resolve the p-value source and LD reference subsets, build the
/// [`ClumpConfig`], run the engine, and return the per-unit summaries. Shared
/// by the CLI dispatch and the entrypoint used by the Python bindings.
///
/// `_threads` is the resolved `runtime.threads` budget of the run; clumping
/// has no per-command thread mapping to feed (its decode/fan-out parallelism
/// is the global pool, which the entry point already sized from this same
/// budget).
pub(crate) fn execute_ld_clump(
    args: &LdClumpArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<Vec<ClumpUnitSummary>, Box<dyn Error>> {
    // The rayon thread pool is configured by the top-level CLI entry. The
    // remote object-store runtime behind scheme-aware sumstats discovery
    // consumes the policy the entry funnel accepted at its composition
    // root — never the thread count.
    let nonempty = |v: &Option<String>| v.as_deref().is_some_and(|s| !s.is_empty());
    empiroar_ld::ld_clump::validate_clump_pvalue_source(
        args.gwas_results.is_some(),
        args.assoc.is_some(),
        args.parquet_results.is_some(),
        nonempty(&args.parquet_variant_id_field),
        nonempty(&args.parquet_ref_field),
        nonempty(&args.parquet_alt_field),
        nonempty(&args.parquet_p_field),
        nonempty(&args.parquet_chrom_field),
        nonempty(&args.parquet_pos_field),
    )
    .map_err(|e| format!("ld-clump: {e}"))?;
    crate::cli::validate::validate_include_samples_exclusive(
        args.include_samples.is_some(),
        args.sample_set_config.is_some(),
        !args.sample_set.is_empty(),
    )?;
    empiroar_ld::ld_clump::validate_clump_parameters(
        args.clump_p1,
        args.clump_p2,
        args.r2,
        args.clump_kb,
    )?;
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        args.write_mode,
        "ld-clump",
        "per-(sample set, phenotype) clump units",
    )?
    .mode();
    let target_chromosomes = parse_chromosomes_from_opt(args.target_chromosomes.clone())?;
    let annotations = RunAnnotations::try_from(&args.annotations)?;
    let sample_subset = args
        .include_samples
        .as_deref()
        .map(LdSampleSubsetProvenance::path_only);
    let report = parameter_report(args, threads)?;
    let opened = RunSession::open(LD_CLUMP_RUN, annotations, args.output.clone(), write_mode);
    let session = match opened {
        Ok(session) => {
            let session = session.with_parameter_report(report.clone());
            report.log("ld-clump", Some(session.run_id().as_str()));
            session
        }
        Err(error) => {
            report.log("ld-clump", None);
            return Err(error.into());
        }
    };
    session.run(
        |_| clump_and_report(args, write_mode, &target_chromosomes),
        || {
            ld_clump_payload(
                args,
                write_mode,
                &target_chromosomes,
                sample_subset,
                clump_sample_set_files(args),
                Vec::new(),
                0,
            )
        },
    )
}

fn clump_resolved(args: &LdClumpArgs, target_chromosomes: &[String]) -> LdClumpResolved {
    LdClumpResolved {
        genetic_data_path: args.genetic_data.clone(),
        output_dir: args.output.clone(),
        gwas_results: args.gwas_results.clone(),
        assoc: args.assoc.clone(),
        parquet_results: args.parquet_results.clone(),
        parquet_variant_id_field: args.parquet_variant_id_field.clone(),
        parquet_ref_field: args.parquet_ref_field.clone(),
        parquet_alt_field: args.parquet_alt_field.clone(),
        parquet_p_field: args.parquet_p_field.clone(),
        parquet_chrom_field: args.parquet_chrom_field.clone(),
        parquet_pos_field: args.parquet_pos_field.clone(),
        parquet_effect_size_field: args.parquet_effect_size_field.clone(),
        parquet_phenotype_field: args.parquet_phenotype_field.clone(),
        parquet_sample_set_field: args.parquet_sample_set_field.clone(),
        clump_id_field: args.clump_id_field.clone(),
        clump_p_field: args.clump_p_field.clone(),
        clump_chrom_field: args.clump_chrom_field.clone(),
        clump_pos_field: args.clump_pos_field.clone(),
        assoc_sample_set: args.assoc_sample_set.clone(),
        assoc_phenotype: args.assoc_phenotype.clone(),
        clump_p1: args.clump_p1,
        clump_p2: args.clump_p2,
        clump_r2: args.r2,
        clump_kb: args.clump_kb,
        clump_mode: args.clump_mode,
        output_layout: args.output_layout,
        r2_bound_skip: args.r2_bound_skip,
        phenotype: args.phenotype.clone(),
        phenotype_list: args.phenotype_list.clone(),
        write_mode: args.write_mode.to_string(),
        include_samples: args.include_samples.clone(),
        sample_set_config: args.sample_set_config.clone(),
        sample_set: args.sample_set.clone(),
        target_chromosomes: target_chromosomes.to_vec(),
    }
}

fn clump_and_report(
    args: &LdClumpArgs,
    write_mode: WriteMode,
    target_chromosomes: &[String],
) -> Result<(Vec<ClumpUnitSummary>, RunReport<LdClumpAnalysisMetadata>), Box<dyn Error>> {
    // A remote roar dataset consumes the policy the entry funnel accepted;
    // a local one is setup-free.
    let repo = ParquetGenotypeRepository::new(&args.genetic_data)?;
    let target_chromosomes = resolve_requested_chromosomes(target_chromosomes, &repo)?;
    let target_chromosomes = target_chromosomes.as_slice();
    let repo_total_samples = repo.metadata.total_sample_count as u32;
    let sample_index = std::sync::Arc::clone(repo.sample_index());

    let phenotype_filter = resolve_phenotype_filter(args)?;

    // Resolve LD reference subsets. Configured sample sets double as the
    // unit filter: when present, only those `sample_set_id`s are clumped.
    let mut sample_sets: Vec<ClumpSampleSet> = Vec::new();
    let mut default_sample_ids: Option<Vec<String>> = None;
    let mut sample_set_filter: Option<Vec<String>> = None;
    let mut sample_subset: Option<LdSampleSubsetProvenance> = None;
    let mut sample_set_files = clump_sample_set_files(args);

    if let Some(include_path) = args.include_samples.as_deref() {
        let ids = read_sample_ids_from_file(include_path)?;
        warn_missing_samples("ld-clump", &ids, &sample_index);
        info!(
            "ld-clump: --include-samples '{}' -> {} ids used as LD reference for all units",
            include_path,
            ids.len()
        );
        sample_subset = Some(LdSampleSubsetProvenance::loaded(include_path, ids.len()));
        default_sample_ids = Some(ids);
    } else if args.sample_set_config.is_some() || !args.sample_set.is_empty() {
        let merged =
            resolve_sample_set_configs(args.sample_set_config.as_deref(), &args.sample_set)?;
        if merged.is_empty() {
            return Err(
                "ld-clump: no sample sets configured. Use --sample-set-config or --sample-set"
                    .into(),
            );
        }
        // Surface the same intersection / missing-id warnings as GWAS.
        let _ = create_sample_sets_from_configs(&merged, &sample_index)?;
        let mut configured_ids = Vec::with_capacity(merged.len());
        for sc in &merged {
            let ids = match &sc.parsed_sample_ids {
                Some(ids) => ids.clone(),
                None => read_sample_ids_from_file(&sc.sample_set_ids)?,
            };
            configured_ids.push(sc.sample_set_id.clone());
            if let Some(file) = sample_set_files
                .iter_mut()
                .find(|file| file.path == sc.sample_set_ids && file.count.is_none())
            {
                file.count = Some(ids.len());
            }
            sample_sets.push(ClumpSampleSet {
                sample_set_id: sc.sample_set_id.clone(),
                sample_ids: Some(ids),
            });
        }
        sample_set_filter = Some(configured_ids);
    } else {
        info!("ld-clump: no sample-set config — using all input samples as the LD reference");
    }

    let p2 = args.clump_p2;
    let target_chromosomes_for_source = if target_chromosomes.is_empty() {
        None
    } else {
        Some(target_chromosomes.to_vec())
    };
    let pvalue_source: Box<dyn PValueSource> = if let Some(root) = &args.gwas_results {
        // The empiroar GWAS schema is just a fixed column mapping over the shared
        // parquet source: grouping from the Hive path, canonical column names.
        let columns = ParquetColumns {
            variant_id_field: Some("genetic_entity_id".to_string()),
            p_field: "p_value".to_string(),
            chrom_field: "chrom".to_string(),
            pos_field: "position".to_string(),
            phenotype_field: Some("phenotype_id".to_string()),
            sample_set_field: Some("sample_set_id".to_string()),
            ..Default::default()
        };
        Box::new(ParquetPValueSource::new(
            root,
            p2,
            columns,
            args.assoc_sample_set.clone(),
            args.assoc_phenotype.clone(),
            phenotype_filter,
            sample_set_filter,
            target_chromosomes_for_source,
        )?)
    } else if let Some(assoc_path) = &args.assoc {
        Box::new(DelimitedTextPValueSource::new(
            assoc_path,
            p2,
            args.assoc_sample_set.clone(),
            args.assoc_phenotype.clone(),
            TextColumns {
                id_field: args.clump_id_field.clone(),
                p_field: args.clump_p_field.clone(),
                chrom_field: args.clump_chrom_field.clone(),
                pos_field: args.clump_pos_field.clone(),
            },
        ))
    } else if let Some(root) = &args.parquet_results {
        let columns = parquet_columns_from_args(args)?;
        Box::new(ParquetPValueSource::new(
            root,
            p2,
            columns,
            args.assoc_sample_set.clone(),
            args.assoc_phenotype.clone(),
            phenotype_filter,
            sample_set_filter,
            target_chromosomes_for_source,
        )?)
    } else {
        unreachable!("p-value source validated above")
    };

    let config = ClumpConfig {
        genetic_data_path: args.genetic_data.clone(),
        output_dir: std::path::PathBuf::from(&args.output),
        p1: args.clump_p1,
        p2: args.clump_p2,
        r2_threshold: args.r2,
        clump_kb: args.clump_kb,
        clump_mode: args.clump_mode,
        r2_bound_skip: args.r2_bound_skip,
        target_chromosomes: target_chromosomes.to_vec(),
        output_layout: args.output_layout,
        sample_sets,
        default_sample_ids,
        // PLINK clumping does not MAF/MAC-filter the LD reference; only the
        // zero-variance auto-drop applies during decode.
        variant_qc: Default::default(),
        write_mode,
    };

    let outcome = run_ld_clump(&repo, repo_total_samples, pvalue_source.as_ref(), &config)?;

    info!(
        "ld-clump complete: {} unit(s) processed, {} skipped -> {}",
        outcome.summaries.len(),
        outcome.skipped_units,
        config.output_dir.display(),
    );
    let payload = ld_clump_payload(
        args,
        write_mode,
        target_chromosomes,
        sample_subset,
        sample_set_files,
        outcome.summaries.clone(),
        outcome.skipped_units,
    );
    Ok((outcome.summaries, RunReport::ok(payload)))
}

fn clump_sample_set_files(args: &LdClumpArgs) -> Vec<LdSampleSubsetProvenance> {
    let mut files = Vec::new();
    if let Some(path) = args.sample_set_config.clone() {
        files.push(LdSampleSubsetProvenance::path_only(path));
    }
    for spec in &args.sample_set {
        if let Some((_, path)) = spec.split_once('=') {
            let path = path.trim();
            if !path.is_empty() {
                files.push(LdSampleSubsetProvenance::path_only(path));
            }
        }
    }
    files
}

fn clump_pvalue_source_label(args: &LdClumpArgs) -> String {
    if let Some(path) = &args.gwas_results {
        format!("gwas:{path}")
    } else if let Some(path) = &args.assoc {
        format!("assoc:{path}")
    } else if let Some(path) = &args.parquet_results {
        format!("parquet:{path}")
    } else {
        "unknown".to_string()
    }
}

/// Sample provenance carries loaded id counts on success and paths only on
/// failure.
fn ld_clump_payload(
    args: &LdClumpArgs,
    write_mode: WriteMode,
    target_chromosomes: &[String],
    sample_subset: Option<LdSampleSubsetProvenance>,
    sample_set_files: Vec<LdSampleSubsetProvenance>,
    units: Vec<ClumpUnitSummary>,
    skipped_units: usize,
) -> LdClumpAnalysisMetadata {
    LdClumpAnalysisMetadata {
        inputs: LdClumpInputs {
            genetic_data_path: args.genetic_data.clone(),
            output_dir: args.output.clone(),
            pvalue_source: clump_pvalue_source_label(args),
        },
        parameters: LdClumpParameters {
            clump_p1: args.clump_p1,
            clump_p2: args.clump_p2,
            clump_r2: args.r2,
            clump_kb: args.clump_kb,
            clump_mode: args.clump_mode,
            output_layout: args.output_layout,
            r2_bound_skip: args.r2_bound_skip,
            write_mode: write_mode.to_string(),
            sample_subset,
            sample_set_files,
            target_chromosomes: target_chromosomes.to_vec(),
        },
        units,
        skipped_units,
    }
}

/// Build the [`ParquetColumns`] mapping from the `--parquet-*-field` args,
/// erroring when a required field is missing.
///
/// The variant id is supplied either directly (`--parquet-variant-id-field`) or
/// composed from `--parquet-ref-field`/`--parquet-alt-field`; the source
/// validates that exactly one of those is configured.
fn parquet_columns_from_args(args: &LdClumpArgs) -> Result<ParquetColumns, Box<dyn Error>> {
    let required = |value: &Option<String>, flag: &str| -> Result<String, Box<dyn Error>> {
        value
            .clone()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| format!("ld-clump: --parquet-results requires {flag}").into())
    };
    let optional = |value: &Option<String>| value.clone().filter(|v| !v.is_empty());
    Ok(ParquetColumns {
        variant_id_field: optional(&args.parquet_variant_id_field),
        ref_field: optional(&args.parquet_ref_field),
        alt_field: optional(&args.parquet_alt_field),
        p_field: required(&args.parquet_p_field, "--parquet-p-field")?,
        chrom_field: required(&args.parquet_chrom_field, "--parquet-chrom-field")?,
        pos_field: required(&args.parquet_pos_field, "--parquet-pos-field")?,
        effect_size_field: optional(&args.parquet_effect_size_field),
        phenotype_field: optional(&args.parquet_phenotype_field),
        sample_set_field: optional(&args.parquet_sample_set_field),
    })
}

/// Merge `--phenotype` (CSV) and `--phenotype-list` (one id per line) into a
/// single allowlist, or `None` when neither is given.
fn resolve_phenotype_filter(args: &LdClumpArgs) -> Result<Option<Vec<String>>, Box<dyn Error>> {
    let mut ids: Vec<String> = Vec::new();
    if let Some(csv) = args.phenotype.as_deref() {
        ids.extend(
            csv.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        );
    }
    if let Some(path) = args.phenotype_list.as_deref() {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("ld-clump: failed to read --phenotype-list '{path}': {e}"))?;
        ids.extend(
            content
                .lines()
                .map(|l| l.trim().to_string())
                .filter(|s| !s.is_empty()),
        );
    }
    if ids.is_empty() {
        return Ok(None);
    }
    ids.sort();
    ids.dedup();
    Ok(Some(ids))
}

fn warn_missing_samples(tag: &str, ids: &[String], sample_index: &SampleIndex) {
    let missing = ids
        .iter()
        .filter(|id| sample_index.get_index(id).is_none())
        .count();
    if missing > 0 {
        warn!(
            "{tag}: {missing} of {} sample ids are missing from the Roar sample index",
            ids.len()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use empiroar_ld::ld_clump::{ClumpMode, ClumpUnitSummary};
    use empiroar_run_metadata_conformance::Golden;

    #[derive(Parser)]
    struct LdClumpTestCli {
        #[command(flatten)]
        args: LdClumpArgs,
    }

    fn unit(sample_set_id: &str, phenotype_id: &str) -> ClumpUnitSummary {
        ClumpUnitSummary {
            sample_set_id: sample_set_id.to_string(),
            phenotype_id: phenotype_id.to_string(),
            clump_p1: 5e-8,
            clump_p2: 1e-4,
            clump_r2: 0.1,
            clump_kb: 250,
            clump_mode: ClumpMode::Parallel,
            sample_count_for_ld: 30,
            significant_records: 40,
            panel_matched_variants: 36,
            working_set_variants: 36,
            num_clumps: 3,
            sum_in_window_candidates: 90,
            num_members: 20,
            num_unassigned: 2,
            total_comparisons: 400,
            r2_bound_skipped: 4,
            elapsed_seconds: 0.75,
            package_version: "0.0.0-fixture".to_string(),
            clumped_at_utc: "2026-01-01T00:00:01Z".to_string(),
            parquet_path: format!(
                "sample_set_id={sample_set_id}/phenotype_id={phenotype_id}/clumps.parquet"
            ),
        }
    }

    #[test]
    fn ld_clump_golden_sidecars() {
        let args = LdClumpTestCli::try_parse_from([
            "ld-clump",
            "--genetic-data",
            "/data/cohort.roar",
            "--output",
            "/results/ld-clump",
            "--gwas-results",
            "/results/gwas",
            "--clump-p1",
            "5e-8",
            "--clump-p2",
            "1e-4",
            "--r2",
            "0.1",
            "--sample-set",
            "EUR=/data/eur.txt",
            "--target-chromosomes",
            "21",
        ])
        .expect("ld-clump clap")
        .args;
        let chromosomes = parse_chromosomes_from_opt(args.target_chromosomes.clone()).unwrap();
        let golden = Golden::new(
            "ld-clump",
            LD_CLUMP_RUN,
            include_str!("../../schemas/ld_clump_run_metadata.schema.json"),
        )
        .with_parameter_report(
            parameter_report(
                &args,
                &empiroar_settings::Sourced::new(1, empiroar_settings::Source::Explicit),
            )
            .expect("ld-clump report"),
        );
        golden.completed(RunReport::ok(ld_clump_payload(
            &args,
            WriteMode::ErrorIfExists,
            &chromosomes,
            None,
            vec![LdSampleSubsetProvenance::loaded("/data/eur.txt", 30)],
            vec![unit("EUR", "t2d"), unit("EUR", "cad")],
            0,
        )));
        let failed = golden.failed(|| {
            ld_clump_payload(
                &args,
                WriteMode::ErrorIfExists,
                &chromosomes,
                None,
                clump_sample_set_files(&args),
                Vec::new(),
                0,
            )
        });
        assert_eq!(
            failed["analysis_specific"]["parameters"]["sample_set_files"],
            serde_json::json!([{"path": "/data/eur.txt"}])
        );
    }
}
