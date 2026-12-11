//! Convert orchestration: PLINK/roar/VCF/BGEN/PGEN/tree-sequence ingest, and
//! PLINK/VCF/BGEN/PGEN/TSV export.
//!
//! The tree-sequence direction is the one that is not always compiled in; see
//! [`trees_ingest`] for why, and for what a build without it does instead.

pub mod bgen_export;
pub mod bgen_ingest;
pub mod binary_ingest;
mod concat_samples;
pub mod convert;
pub mod convert_input_staging;
mod export_target;
pub mod filter_refusal;
pub mod optimize_layout;
pub mod parameter_report;
pub mod pgen_export;
pub mod pgen_ingest;
mod plink_ingest;
pub mod run;
mod sharded_write;
pub mod trees_ingest;
mod tsv_export;
pub mod vcf_ingest;

pub use convert::{
    wrap_with_minor_encoding, write_conversion_report_with_storage, AlignmentStatus, AlleleAligner,
    AlleleAlignment, BatchAlignmentReport, ConversionReport, ConversionReportAccumulator,
    ConversionReportMetadata, FastaReferenceGenome, KeptAlignment, KeptProvenance,
    MinorEncodingSource, ObservedAlleles, PlinkAlleleAligner, ReferenceAligningSource,
    ReferenceGenome, ReferenceUnalignedVariants, SkipReason, SkippedVariant,
    SKIPPED_VARIANTS_SAMPLE_LIMIT,
};
pub use parameter_report::{
    parameter_report, ConvertInvocation, ConvertReportFlags, REPORT_ALLOWLIST,
};
pub use plink_ingest::execute_plink_conversion;
pub use run::{
    execute_roar_conversion, execute_roar_to_plink_export, execute_roar_to_tsv_export,
    execute_roar_to_vcf_export, ConvertConfig, ConvertInputFormat, ConvertOutputFormat,
};

/// The VCF crate, re-exported so the `empiroar` facade reaches it without taking a
/// direct dependency on it. The generated CLI/pyo3 config code renders value-enum
/// types as paths from the facade (`empiroar::vcf::MultiallelicPolicy`), so the
/// policy enums have to be nameable there.
pub use empiroar_vcf as vcf;

pub use bgen_export::{execute_roar_to_bgen_export, BgenExportSettings};
pub use bgen_ingest::{execute_bgen_conversion, BgenIngestSettings};
/// The BGEN crate, re-exported for the same reason as `vcf` above: the generated
/// CLI/pyo3 config code renders value-enum types as paths from the facade
/// (`empiroar::bgen::SymbolicAllelePolicy`), so they have to be nameable there.
pub use empiroar_bgen as bgen;
pub use vcf_ingest::{execute_vcf_conversion, VcfIngestSettings};

/// The PGEN crate, re-exported for the same reason as `vcf` and `bgen` above:
/// the generated CLI/pyo3 config code renders value-enum types as paths from the
/// facade (`empiroar::pgen::RemoteAccess`), so they have to be nameable there.
pub use empiroar_pgen as pgen;
pub use pgen_export::execute_roar_to_pgen_export;
pub use pgen_ingest::{execute_pgen_conversion, PgenIngestSettings};

/// The tree-sequence crate, re-exported for the same reason as `vcf`, `bgen` and
/// `pgen` above — a caller that configures a `--from trees` run has to be able to
/// name `ChromLayout` and `PlanPolicy` without taking a second dependency. Absent
/// from a build without the `trees` feature, along with the ingest it configures.
#[cfg(feature = "trees")]
pub use empiroar_trees as trees;
pub use trees_ingest::{execute_trees_conversion, TreesCliFlags, TreesIngestSettings};

use std::error::Error;

use run::ConvertOutputPlan;

/// Run convert from a resolved config.
///
/// The write mode is admitted for the resolved output plan before anything is
/// opened, and an export's target files are checked before its input is.
pub fn run_convert(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    let admitted = ConvertOutputPlan::resolve(&config).admit(config.write_mode)?;
    match *admitted.plan() {
        ConvertOutputPlan::Export(to) => {
            export_target::ExportTarget::of(to, &config.output_path).check(admitted.mode())?;
            match to {
                ConvertOutputFormat::Plink => run::export_plink(config),
                ConvertOutputFormat::Vcf => run::export_vcf(config),
                ConvertOutputFormat::Bgen => bgen_export::export_bgen(config),
                ConvertOutputFormat::Pgen => pgen_export::export_pgen(config, &admitted),
                ConvertOutputFormat::Tsv => run::export_tsv(config),
                ConvertOutputFormat::Roar => Err("internal: --to roar is not an export".into()),
            }
        }
        ConvertOutputPlan::ConcatSamples => match config.from {
            ConvertInputFormat::Bgen => bgen_ingest::execute_bgen_concat(config, &admitted),
            _ => concat_samples::execute_concat_samples(config, &admitted),
        },
        ConvertOutputPlan::RoarRewrite => run::rewrite_roar(config),
        ConvertOutputPlan::Ingest(from) => match from {
            ConvertInputFormat::Plink => execute_plink_conversion(config),
            ConvertInputFormat::Vcf => execute_vcf_conversion(config),
            ConvertInputFormat::Bgen => execute_bgen_conversion(config),
            ConvertInputFormat::Pgen => execute_pgen_conversion(config),
            ConvertInputFormat::Trees => execute_trees_conversion(config),
            ConvertInputFormat::Roar => Err("internal: --from roar is not an ingest".into()),
        },
    }
}
