//! Reference-aware allele alignment during genotype conversion.
//!
//! Internal layout (private submodules; their public items are re-exported
//! here): shared abstractions live in `allele_alignment`; format-specific
//! policies in `plink_alignment`; FASTA lookup in `fasta_reference`.

mod allele_alignment;
mod fasta_reference;
mod minor_encoding;
mod plink_alignment;
pub(crate) mod ref_from_id_preflight;

pub use allele_alignment::{
    write_conversion_report_with_storage, AlignmentStatus, AlleleAligner, AlleleAlignment,
    BatchAlignmentReport, ConversionReport, ConversionReportAccumulator, ConversionReportMetadata,
    KeptAlignment, KeptProvenance, ObservedAlleles, ReferenceAligningSource, ReferenceGenome,
    SkipReason, SkippedVariant, SKIPPED_VARIANTS_SAMPLE_LIMIT,
};
pub use empiroar_core::ReferenceUnalignedVariants;
pub use fasta_reference::FastaReferenceGenome;
pub use minor_encoding::{wrap_with_minor_encoding, MinorEncodingSource};
pub use plink_alignment::PlinkAlleleAligner;
