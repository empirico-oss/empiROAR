use crate::cli::args::VariantFilterArgs;
use std::error::Error;

use empiroar_identity::variant_utils::load_regional_intervals;
use empiroar_variant_ops::variant_filter::{VariantFilterConfig, DEFAULT_DESCRIPTION};

pub(crate) fn variant_filter_config_from_args(
    a: VariantFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<VariantFilterConfig, Box<dyn Error>> {
    let num_threads = crate::cli::common::effective_thread_count(threads);
    let description = a.annotations.catalog_description(DEFAULT_DESCRIPTION);
    let rows_per_batch = a.rows_per_batch;
    let batches_per_file = a.batches_per_file;
    let genotype_compression = a.genotype_compression;
    let resource_profile_enabled = a.resource_profile;
    let resource_profile_interval_seconds =
        crate::cli::common::clamped_resource_profile_interval(a.resource_profile_interval);
    let resource_profile_output_timeseries = a.resource_profile_output_timeseries.clone();
    let regions = a
        .region
        .as_deref()
        .map(|source| load_regional_intervals(source, "--region"))
        .transpose()?
        .unwrap_or_default();

    Ok(VariantFilterConfig {
        input_path: a.input.clone(),
        output_path: a.output.clone(),
        include_samples_file: a.include_samples.clone(),
        exclude_samples_file: a.exclude_samples.clone(),
        variant_list_file: a.variant_list.clone(),
        regions,
        min_mac: a.variant_qc.min_mac,
        max_mac: a.variant_qc.max_mac,
        min_maf: a.variant_qc.min_maf,
        max_maf: a.variant_qc.max_maf,
        max_missingness: a.variant_qc.max_missing,
        min_hwe_pvalue: a.min_hwe,
        qc_samples_file: a.qc_samples.clone(),
        num_threads,
        description,
        rows_per_batch,
        batches_per_file,
        genotype_compression,
        write_mode: a.write_mode,
        resource_profile_enabled,
        resource_profile_interval_seconds,
        resource_profile_output_timeseries,
        ..VariantFilterConfig::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn config(extra: &[&str]) -> VariantFilterConfig {
        let cli = crate::cli::Cli::try_parse_from(
            [
                "empiroar",
                "variant-filter",
                "--input",
                "in.roar",
                "--output",
                "out.roar",
            ]
            .into_iter()
            .chain(extra.iter().copied()),
        )
        .expect("parse");
        let Some(crate::cli::Commands::VariantFilter(args)) = cli.command else {
            panic!("expected VariantFilter");
        };
        variant_filter_config_from_args(
            args,
            &empiroar_settings::Sourced::new(1, empiroar_settings::Source::Default),
        )
        .expect("config")
    }

    #[test]
    fn description_flag_sets_the_catalog_description() {
        assert_eq!(
            config(&["--description", "operator text"]).description,
            "operator text"
        );
    }

    /// An unset, empty or whitespace-only description falls back to the
    /// domain default, as the run record drops a blank description.
    #[test]
    fn blank_description_keeps_the_domain_default() {
        assert_eq!(config(&[]).description, DEFAULT_DESCRIPTION);
        assert_eq!(
            config(&["--description", ""]).description,
            DEFAULT_DESCRIPTION
        );
        assert_eq!(
            config(&["--description", "  "]).description,
            DEFAULT_DESCRIPTION
        );
    }
}
