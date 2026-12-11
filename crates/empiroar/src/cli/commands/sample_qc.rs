use crate::cli::args::SampleQcArgs;
use crate::cli::common::parse_chromosomes_from_opt;
use std::error::Error;

use empiroar_identity::sample_set_config::parse_cli_sample_set_overrides;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_variant_ops::run::{SampleQcConfig, SampleSetConfig};
use log::warn;

const ALL_SAMPLES: &str = "all_samples";

pub(crate) fn sample_qc_config_from_args(
    a: SampleQcArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<SampleQcConfig, Box<dyn Error>> {
    // Parse-only: checks `ID=PATH` and that the file exists. It does not
    // read the file and does not accept a JSONL path, so a variant-qc JSONL
    // cannot arrive here as a sample set.
    let named = parse_cli_sample_set_overrides(&a.sample_set)?;
    let mut sample_sets = Vec::new();
    if a.all_samples || named.is_empty() {
        sample_sets.push(SampleSetConfig {
            name: ALL_SAMPLES.to_string(),
            sample_file: None,
            sample_indices: None,
            all_samples: true,
        });
    }
    // Two `--sample-set` flags with the same id: the later path replaces the
    // earlier one in place, and the replacement is warned. Append happens
    // only for an id not already present. `merge_sample_set_configs` does the
    // same in-place replace for a JSONL id.
    let mut index_by_id = std::collections::HashMap::new();
    for config in named {
        if config.sample_set_id == ALL_SAMPLES && a.all_samples {
            return Err(format!(
                "sample-qc: sample set id '{ALL_SAMPLES}' collides with --all-samples"
            )
            .into());
        }
        // The id is the Hive `sample_set_id`. Reject `/`, space, an empty id,
        // and the Hive null sentinel here, before the genotype repo is opened.
        // A direct config that skipped the shared parser still needs this.
        empiroar_storage::partition_encoding::build_partition_segment(
            empiroar_storage::partition_columns::SAMPLE_SET_ID,
            &config.sample_set_id,
        )
        .map_err(|e| format!("Invalid sample_set_id '{}': {e}", config.sample_set_id))?;
        let set = SampleSetConfig {
            name: config.sample_set_id.clone(),
            sample_file: Some(config.sample_set_ids),
            sample_indices: None,
            all_samples: false,
        };
        if let Some(warning) = replace_or_push(&mut sample_sets, &mut index_by_id, set) {
            warn!("{warning}");
        }
    }

    Ok(SampleQcConfig {
        genetic_data_path: a.genetic_data,
        output_path: a.output,
        num_threads: crate::cli::common::effective_thread_count(threads),
        batch_size: a.batch_size,
        sample_sets,
        variant_list_file: a.variant_list,
        chromosomes: parse_chromosomes_from_opt(a.chromosomes)?,
        memory_mib: a.sample_qc_memory_mib,
        write_mode: a.write_mode,
        annotations: RunAnnotations::try_from(&a.annotations)?,
    })
}

/// Later path replaces an earlier one with the same id. `Some` is the warning
/// the production path logs; `None` means the id was new and was appended.
pub(crate) fn replace_or_push(
    sample_sets: &mut Vec<SampleSetConfig>,
    index_by_id: &mut std::collections::HashMap<String, usize>,
    set: SampleSetConfig,
) -> Option<String> {
    if let Some(&idx) = index_by_id.get(&set.name) {
        let old = sample_sets[idx]
            .sample_file
            .clone()
            .unwrap_or_else(|| "(none)".to_string());
        let new = set
            .sample_file
            .clone()
            .unwrap_or_else(|| "(none)".to_string());
        let warning = format!(
            "sample-qc: sample_set '{}' replaces earlier --sample-set path\n   Old: {old}\n   New: {new}",
            set.name
        );
        sample_sets[idx] = set;
        Some(warning)
    } else {
        index_by_id.insert(set.name.clone(), sample_sets.len());
        sample_sets.push(set);
        None
    }
}
