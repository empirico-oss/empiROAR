use crate::cli::args::SampleArgs;
use std::error::Error;

use empiroar_experimental::sample::{SampleConfig, DEFAULT_DESCRIPTION};

pub(crate) fn sample_config_from_args(
    a: SampleArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<SampleConfig, Box<dyn Error>> {
    let num_threads = crate::cli::common::effective_thread_count(threads);
    let resource_profile_interval_seconds =
        crate::cli::common::clamped_resource_profile_interval(a.resource_profile_interval);

    let config = SampleConfig {
        input_path: a.input,
        output_path: a.output,
        count: a.count,
        fraction: a.fraction,
        seed: a.seed,
        num_threads,
        description: a.annotations.catalog_description(DEFAULT_DESCRIPTION),
        rows_per_batch: a.rows_per_batch,
        batches_per_file: a.batches_per_file,
        genotype_compression: a.genotype_compression,
        write_mode: a.write_mode,
        resource_profile_enabled: a.resource_profile,
        resource_profile_interval_seconds,
        resource_profile_output_timeseries: a.resource_profile_output_timeseries,
    };

    // Validate the selection mode up front so `experimental sample` fails fast with
    // a clear message rather than deferring to the domain layer.
    config.resolve_mode()?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn config(extra: &[&str]) -> SampleConfig {
        let cli = crate::cli::Cli::try_parse_from(
            [
                "empiroar",
                "experimental",
                "sample",
                "--input",
                "in.roar",
                "--output",
                "out.roar",
                "--count",
                "1",
            ]
            .into_iter()
            .chain(extra.iter().copied()),
        )
        .expect("parse");
        let Some(crate::cli::Commands::Experimental(crate::cli::ExperimentalArgs {
            command: crate::cli::ExperimentalCommands::Sample(args),
        })) = cli.command
        else {
            panic!("expected Sample");
        };
        sample_config_from_args(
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
