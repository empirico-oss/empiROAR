use log::info;
use std::error::Error;

use super::args::{GwasArgs, GwasConditionalArgs, GwasConditionalLociArgs};
use super::commands;

fn parameter_source(from_python: bool) -> empiroar_runtime::parameter_report::ParameterSource {
    if from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    }
}

/// The report `run` logs and stores. Logging flags do not change the value.
///
/// This entry is a different process from [`run`]. It resolves `--variant-list`
/// once for the displayed count and drops the allowlist. `run` does not call
/// this function; prepare is the scan-path load.
pub fn parameter_report(
    args: &GwasArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let mut config = commands::gwas_config_from_args(args.clone(), threads)?;
    commands::load_variant_covariate_dosages(
        &mut config,
        &commands::variant_covariate_ids(&args.variant_covariates),
    )?;
    let variant_list_id_count = display_variant_list_id_count(config.variant_list.as_deref())?;
    Ok(empiroar_gwas::parameter_report(
        &config,
        &args.occurrences,
        parameter_source(args.from_python),
        args.threads_explicit,
        args.output_schema_allow_partial,
        commands::variant_list_source(args).as_deref(),
        variant_list_id_count,
    )?)
}

/// Id count for a display report. `None` when the flag is absent.
///
/// Intervals count as zero. The allowlist is dropped before the report is
/// built, so the ids are not stored on the config.
fn display_variant_list_id_count(source: Option<&str>) -> Result<Option<usize>, Box<dyn Error>> {
    let Some(source) = source.filter(|value| !value.trim().is_empty()) else {
        return Ok(None);
    };
    let selection = empiroar_identity::variant_utils::SampleSetAllowlists::new(&[], &[], None)
        .load_selection(
            source,
            &empiroar_identity::variant_source::SampleSetBinding::Cohort,
            "--variant-list",
        )?;
    Ok(Some(
        selection
            .allowlist
            .as_ref()
            .map(empiroar_identity::variant_utils::Allowlist::len)
            .unwrap_or(0),
    ))
}

pub fn run(
    args: &GwasArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    info!("Starting high-performance STREAMING GWAS analysis...");
    let mut config = commands::gwas_config_from_args(args.clone(), threads)?;
    // Dosages load after the correction resolves, so a missing genotype file
    // cannot hide the SPA covariate error, and a config test can read the
    // correction without opening a dataset.
    commands::load_variant_covariate_dosages(
        &mut config,
        &commands::variant_covariate_ids(&args.variant_covariates),
    )?;
    // The skip fields are empty unless a boundary filled them.
    // `attach_gwas_occurrences` fills them from argv. Python's dispatch fills
    // them from `GwasConfig::explicit_parameters()` before `into_args` returns,
    // because `into_args` projects values only. A constructed `GwasArgs`
    // (tests, `with_required_paths`) keeps the empty set: every report entry
    // is then `default` or `derived`.
    let source = parameter_source(args.from_python);
    empiroar_gwas::run::execute_gwas_analysis_with_report_flags(
        config,
        args.occurrences.clone(),
        source,
        args.threads_explicit,
        args.output_schema_allow_partial,
        commands::variant_list_source(args),
        empiroar_gwas::run::SharedRunHandles::default(),
    )
    .map(|_| ())
}

fn conditional_explicit(args: &GwasConditionalArgs) -> std::collections::BTreeSet<String> {
    let mut explicit = args.occurrences.clone();
    explicit.extend(args.gwas.occurrences.iter().cloned());
    explicit
}

/// The one conditional report `run_conditional` logs. Does not log.
pub fn conditional_parameter_report(
    args: &GwasConditionalArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let config = commands::gwas_conditional_config_from_args(args.clone(), threads)?;
    Ok(empiroar_gwas::conditional_parameter_report(
        &config,
        &conditional_explicit(args),
        parameter_source(args.from_python || args.gwas.from_python),
        args.threads_explicit || args.gwas.threads_explicit,
        args.gwas.output_schema_allow_partial,
        commands::variant_list_source(&args.gwas).as_deref(),
    )?)
}

/// Run stepwise conditional GWAS analysis within a region.
pub fn run_conditional(
    args: &GwasConditionalArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    info!("Starting stepwise conditional GWAS analysis...");
    empiroar_gwas::admit_gwas_conditional_write_mode(args.gwas.write_mode)?;
    let config = commands::gwas_conditional_config_from_args(args.clone(), threads)?;
    // The nested GWAS set is the same object after `set_occurrences`. A
    // Python caller may have filled only the nested set.
    let explicit = conditional_explicit(args);
    let source = parameter_source(args.from_python || args.gwas.from_python);
    empiroar_gwas::run_gwas_conditional_with_provenance(
        config,
        empiroar_gwas::ConditionalProvenance {
            explicit,
            source,
            threads_explicit: args.threads_explicit || args.gwas.threads_explicit,
            output_schema_allow_partial: args.gwas.output_schema_allow_partial,
            variant_list_source: commands::variant_list_source(&args.gwas),
        },
    )?;
    Ok(())
}

/// Run genome-wide stepwise conditional loci analysis: discover loci from an
/// existing GWAS output, then condition within each.
pub fn run_conditional_loci(
    args: &GwasConditionalLociArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    execute_conditional_loci(args, threads)?;
    Ok(())
}

/// The one loci report `run_conditional_loci` logs. Does not log.
pub fn conditional_loci_parameter_report(
    args: &GwasConditionalLociArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let config = commands::gwas_conditional_loci_config_from_args(args.clone(), threads)?;
    Ok(empiroar_gwas::conditional_loci_parameter_report(
        &config,
        &conditional_loci_explicit(args),
        parameter_source(args.from_python || args.gwas.from_python),
        args.threads_explicit || args.gwas.threads_explicit,
        args.gwas.output_schema_allow_partial,
        commands::variant_list_source(&args.gwas).as_deref(),
    )?)
}

fn conditional_loci_explicit(args: &GwasConditionalLociArgs) -> std::collections::BTreeSet<String> {
    let mut explicit = args.occurrences.clone();
    explicit.extend(args.gwas.occurrences.iter().cloned());
    explicit
}

pub(crate) fn execute_conditional_loci(
    args: &GwasConditionalLociArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_gwas::ConditionalLociOutcome, Box<dyn Error>> {
    info!("Starting genome-wide stepwise conditional loci analysis...");
    empiroar_gwas::admit_gwas_conditional_loci_write_mode(args.gwas.write_mode)?;
    let config = commands::gwas_conditional_loci_config_from_args(args.clone(), threads)?;
    let explicit = conditional_loci_explicit(args);
    let source = parameter_source(args.from_python || args.gwas.from_python);
    let outcome = empiroar_gwas::run_gwas_conditional_loci_with_provenance(
        config,
        empiroar_gwas::ConditionalLociProvenance {
            explicit,
            source,
            threads_explicit: args.threads_explicit || args.gwas.threads_explicit,
            output_schema_allow_partial: args.gwas.output_schema_allow_partial,
            variant_list_source: commands::variant_list_source(&args.gwas),
        },
    )?;
    info!(
        "Conditional-loci analysis complete: {} loci, {} total rounds (run id {})",
        outcome.loci.len(),
        outcome.total_rounds,
        outcome.run_id
    );
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use empiroar_settings::{Source, Sourced};

    #[derive(Parser)]
    struct ConditionalCli {
        #[command(flatten)]
        args: GwasConditionalArgs,
    }

    #[derive(Parser)]
    struct LociCli {
        #[command(flatten)]
        args: GwasConditionalLociArgs,
    }

    /// A skip run over missing inputs into `{temp}/out`.
    fn skip_argv<'a>(command: &'a str, output: &'a str, inputs: &[&'a str]) -> Vec<&'a str> {
        let mut argv = vec![
            command,
            "--genetic-data",
            "/missing/g.roar",
            "--phenotype-data",
            "/missing/p.parquet",
            "--output",
            output,
            "--write-mode",
            "append-skip-existing",
        ];
        argv.extend_from_slice(inputs);
        argv
    }

    fn assert_refused_without_sidecar(err: Box<dyn Error>, expected: &str, output: &str) {
        assert_eq!(err.to_string(), expected);
        let metadata = std::path::Path::new(output).join("metadata");
        assert!(!metadata.exists(), "a refused run writes no sidecar");
    }

    #[test]
    fn conditional_skip_is_refused_before_its_input_files_are_read() {
        for inputs in [
            &["--phenotype-list", "/missing/phenotypes.txt"][..],
            &[
                "--phenotypes",
                "bmi",
                "--sample-set-config",
                "/missing/sets.jsonl",
            ],
        ] {
            let temp = tempfile::tempdir().unwrap();
            let output = temp.path().join("out");
            let output = output.to_str().unwrap();
            let mut argv = skip_argv("gwas-conditional", output, &["--region", "chr1:1-1000"]);
            argv.extend_from_slice(inputs);
            let args = ConditionalCli::try_parse_from(argv).unwrap().args;

            let err = run_conditional(&args, &Sourced::new(1, Source::Explicit))
                .expect_err("a conditional run has no unit to skip");

            assert_refused_without_sidecar(
                err,
                "gwas-conditional: --write-mode append-skip-existing is not supported for a \
                 conditional region run; supported: error-if-exists, overwrite",
                output,
            );
        }
    }

    #[test]
    fn loci_skip_is_refused_before_its_sample_set_file_is_read() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("out");
        let output = output.to_str().unwrap();
        let argv = skip_argv(
            "gwas-conditional-loci",
            output,
            &[
                "--gwas-output",
                "/missing/gwas",
                "--phenotypes",
                "bmi",
                "--sample-set",
                "eur=/missing/eur.txt",
            ],
        );
        let args = LociCli::try_parse_from(argv).unwrap().args;

        let err = execute_conditional_loci(&args, &Sourced::new(1, Source::Explicit))
            .expect_err("a conditional-loci run has no unit to skip");

        assert_refused_without_sidecar(
            err,
            "gwas-conditional-loci: --write-mode append-skip-existing is not supported for a \
             conditional-loci run; supported: error-if-exists, overwrite",
            output,
        );
    }
}
