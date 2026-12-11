//! `--to bgen`: the convert-side wiring around `empiroar_bgen::export`.
//!
//! Thin by design. Everything about BGEN bytes lives in `empiroar-bgen`; what
//! belongs here is resolving a `ConvertConfig` into that crate's own config and
//! reporting the outcome the way every other convert mode does.

use std::error::Error;
use std::sync::Arc;

use empiroar_bgen::export::{run_export, BgenExportConfig};
use empiroar_bgen::write::BgenWriteOptions;
use log::info;

use crate::run::{ConvertConfig, ConvertOutputFormat};

/// Everything `--to bgen` needs that no other output format has.
#[derive(Debug, Clone, Default)]
pub struct BgenExportSettings {
    /// Container options; defaults are layout 2, zlib, 8 bits.
    pub write: BgenWriteOptions,
}

/// roar → BGEN export.
pub fn execute_roar_to_bgen_export(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    crate::run::run_export_entry(
        config,
        ConvertOutputFormat::Bgen,
        "execute_roar_to_bgen_export",
    )
}

pub(crate) fn export_bgen(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    config.reject_hard_calls("--to bgen")?;
    let input_path = config
        .input_path
        .as_deref()
        .ok_or("`convert --to bgen` requires --input/-i (roar dataset path)")?;

    let storage: Arc<dyn empiroar_storage::StorageBackend> =
        empiroar_storage::create_storage_backend(&config.output_path)
            .map_err(|e| -> Box<dyn Error> { e })?;

    let export = BgenExportConfig {
        input_path: input_path.to_string(),
        output_path: config.output_path.clone(),
        write: config.bgen_export.write,
        variant_list_file: config.variant_list_file.clone(),
        include_samples_file: config.filter_sample_set_file.clone(),
        exclude_samples_file: config.exclude_sample_set_file.clone(),
        chromosomes: config.chromosomes.clone(),
    };

    let result = run_export(&export, storage)?;
    info!(
        "BGEN export complete: {} variant(s) and {} sample(s) written to {}",
        result.variants_written, result.samples_written, result.output_path
    );
    // ROAR stores hard calls, so the probabilities written here are 1.0 on the
    // called genotype. Said once, plainly, because a downstream tool cannot tell
    // this file from an imputed one by looking at it.
    info!(
        "the exported probabilities are hard calls: a roar dataset carries no posteriors, so \
         these are 1.0 on the called genotype rather than the original imputation output"
    );
    Ok(())
}
