use crate::cli::args::VariantQcArgs;
use crate::cli::common::parse_chromosomes_from_opt;
use std::error::Error;

use empiroar_identity::sample_set_config::resolve_sample_set_configs;
use empiroar_identity::variant_utils::load_regional_intervals;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_variant_ops::run::{SampleSetConfig, VariantQcConfig};
use log::warn;

pub(crate) fn variant_qc_config_from_args(
    a: VariantQcArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<VariantQcConfig, Box<dyn Error>> {
    let genetic_data_path = a.genetic_data.clone();
    let output_path = a.output.clone();
    let num_threads = crate::cli::common::effective_thread_count(threads);
    let hwe_enabled = a.hwe;
    let batch_size = a.batch_size;

    let sample_sets = resolve_sample_sets(&a)?;

    let include_missing_sample_ids = a.missing_sample_ids;
    let include_ref_sample_ids = a.ref_sample_ids;
    let include_sample_ids = a.sample_ids || include_missing_sample_ids || include_ref_sample_ids;

    let variant_list_file = a.variant_list.clone();
    let regions = a
        .region
        .as_deref()
        .map(|source| load_regional_intervals(source, "--region"))
        .transpose()?
        .unwrap_or_default();
    let chromosomes = parse_chromosomes_from_opt(a.chromosomes.clone())?;

    Ok(VariantQcConfig {
        genetic_data_path,
        output_path,
        num_threads,
        hwe_enabled,
        batch_size,
        sample_sets,
        include_sample_ids,
        include_missing_sample_ids,
        include_ref_sample_ids,
        variant_list_file,
        regions,
        chromosomes,
        write_mode: a.write_mode,
        annotations: RunAnnotations::try_from(&a.annotations)?,
    })
}

const ALL_SAMPLES: &str = "all_samples";

fn all_samples_set() -> SampleSetConfig {
    SampleSetConfig {
        name: ALL_SAMPLES.to_string(),
        sample_file: None,
        sample_indices: None,
        all_samples: true,
    }
}

/// The run's sample sets, decided from the parsed args alone so an embedder
/// (whose process argv is not the variant-qc argv) gets the CLI's behavior.
///
/// `all_samples` is included when `--all-samples` is set or no named sample set
/// was given. Named sets (`--sample-set`, `--sample-set-config`) keep exactly
/// the ids the operator chose, because those ids become the output
/// `sample_set_id` partitions; no id is ever minted here.
fn resolve_sample_sets(a: &VariantQcArgs) -> Result<Vec<SampleSetConfig>, Box<dyn Error>> {
    let named = resolve_sample_set_configs(a.sample_set_config.as_deref(), &a.sample_set)?;
    if a.sample_set_config.is_some() && named.is_empty() {
        return Err("variant-qc: --sample-set-config declared no sample sets".into());
    }

    let no_sets_given = named.is_empty();
    let mut sample_sets = Vec::new();
    if a.all_samples || no_sets_given {
        sample_sets.push(all_samples_set());
    }

    for config in named {
        if config.sample_set_id == ALL_SAMPLES && a.all_samples {
            return Err(format!(
                "variant-qc: sample set id '{ALL_SAMPLES}' collides with --all-samples"
            )
            .into());
        }
        if config.variant_qc.is_some() {
            warn!(
                "variant-qc: ignoring variant_qc thresholds on sample set '{}'; \
                 variant-qc reports metrics and applies no filter",
                config.sample_set_id
            );
        }
        sample_sets.push(SampleSetConfig {
            name: config.sample_set_id,
            sample_file: Some(config.sample_set_ids),
            sample_indices: None,
            all_samples: false,
        });
    }

    Ok(sample_sets)
}
