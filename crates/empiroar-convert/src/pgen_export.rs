//! `--to pgen`: the convert-side wiring around `empiroar_pgen::export`.
//!
//! Thin by design. Everything about PGEN bytes lives in `empiroar-pgen`; what
//! belongs here is resolving a `ConvertConfig` into that crate's own config and
//! reporting the outcome the way every other convert mode does.

use std::error::Error;
use std::sync::Arc;

use empiroar_pgen::export::{run_export, ExistingFileset, PgenExportConfig};
use empiroar_storage::fileset::ExistingMembers;
use empiroar_storage::{AdmittedWritePlan, WriteMode};
use log::info;

use crate::run::{ConvertConfig, ConvertOutputFormat, ConvertOutputPlan};

/// roar → PGEN export.
pub fn execute_roar_to_pgen_export(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    crate::run::run_export_entry(
        config,
        ConvertOutputFormat::Pgen,
        "execute_roar_to_pgen_export",
    )
}

pub(crate) fn export_pgen(
    config: ConvertConfig,
    admitted: &AdmittedWritePlan<ConvertOutputPlan>,
) -> Result<(), Box<dyn Error>> {
    config.reject_hard_calls("--to pgen")?;
    let input_path = config
        .input_path
        .as_deref()
        .ok_or("`convert --to pgen` requires --input/-i (roar dataset path)")?;

    let storage: Arc<dyn empiroar_storage::StorageBackend> =
        empiroar_storage::create_storage_backend(&config.output_path)
            .map_err(|e| -> Box<dyn Error> { e })?;

    let export = PgenExportConfig {
        input_path: input_path.to_string(),
        // `--output` is the fileset prefix, not a filename; `run_export`
        // refuses one that names a member.
        output_prefix: config.output_path.clone(),
        variant_list_file: config.variant_list_file.clone(),
        include_samples_file: config.filter_sample_set_file.clone(),
        exclude_samples_file: config.exclude_sample_set_file.clone(),
        chromosomes: config.chromosomes.clone(),
        existing: match admitted.mode() {
            WriteMode::Overwrite => ExistingFileset::Replace,
            WriteMode::ErrorIfExists | WriteMode::AppendSkipExisting => ExistingFileset::Refuse,
        },
    };

    let result =
        run_export(&export, storage).map_err(|error| as_export_refusal(error, admitted.mode()))?;
    info!(
        "PGEN export complete: {} variant(s) and {} sample(s) written to {}, {} and {}",
        result.variants_written,
        result.samples_written,
        result.pgen_path,
        result.pvar_path,
        result.psam_path
    );
    // Said once, plainly: a PGEN can hold dosages and phase, and one written
    // from a roar dataset holds neither, because roar never had them to lose.
    // A downstream tool cannot tell this file from one that was always hard
    // calls by looking at it.
    info!(
        "the exported fileset is hard calls only: a roar dataset carries no dosages and no \
         phase, so nothing that was present in an original PGEN is restored here"
    );
    Ok(())
}

/// The publisher's refusal of an existing fileset, in the words every other
/// export's refusal uses. Any other error, a held claim included, is unchanged.
fn as_export_refusal(error: Box<dyn Error>, mode: WriteMode) -> Box<dyn Error> {
    let existing = error
        .downcast_ref::<std::io::Error>()
        .and_then(std::io::Error::get_ref)
        .and_then(|inner| inner.downcast_ref::<ExistingMembers>());
    match existing {
        Some(members) => {
            let present: Vec<&str> = members.present().iter().map(String::as_str).collect();
            crate::export_target::existing_export_refusal(ConvertOutputFormat::Pgen, &present, mode)
                .into()
        }
        None => error,
    }
}
