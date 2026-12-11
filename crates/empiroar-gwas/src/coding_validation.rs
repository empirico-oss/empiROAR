//! Genotype coding validation and error recording for GWAS blocks.

use std::fmt;

use crate::entities::{GwasError, GwasErrorKind, GwasErrorPayload};
use crate::error_ledger;
use crate::string_interner::StringInterner;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, VariantCodingMismatch};

/// Failure from forced Firth reprocess on a single variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FirthReprocessError {
    CodingMismatch(VariantCodingMismatch),
    Other(String),
}

impl fmt::Display for FirthReprocessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CodingMismatch(mismatch) => mismatch.fmt(f),
            Self::Other(message) => message.fmt(f),
        }
    }
}

impl std::error::Error for FirthReprocessError {}

impl From<VariantCodingMismatch> for FirthReprocessError {
    fn from(mismatch: VariantCodingMismatch) -> Self {
        Self::CodingMismatch(mismatch)
    }
}

/// Audit a variant block once. On failure returns the first mismatch found.
pub fn audit_variant_block(
    coding: DatasetGenotypeCoding,
    variants: &[ETXRoaringGenotype],
) -> Result<(), VariantCodingMismatch> {
    coding.audit_variant_block(variants)
}

/// Audit a variant block once; on failure record structured mismatches for each
/// `(sample_set, phenotype, chromosome)` scope and return the mismatch.
pub fn ensure_block_coding_recorded(
    recorder: &dyn empiroar_runtime::run_errors::ErrorRecorder<
        crate::entities::GwasWorkUnit,
        GwasErrorKind,
        GwasErrorPayload,
    >,
    interner: &StringInterner,
    variants: &[ETXRoaringGenotype],
    coding: DatasetGenotypeCoding,
    sample_set_id: &str,
    phenotype_ids: &[&str],
    chromosome: &str,
) -> Result<(), VariantCodingMismatch> {
    match audit_variant_block(coding, variants) {
        Ok(()) => Ok(()),
        Err(mismatch) => {
            for phenotype_id in phenotype_ids {
                record_coding_mismatch_triplet(
                    recorder,
                    interner,
                    sample_set_id,
                    phenotype_id,
                    chromosome,
                    &mismatch,
                );
            }
            Err(mismatch)
        }
    }
}

/// Record a per-triplet coding mismatch with structured payload.
pub fn record_coding_mismatch_triplet(
    recorder: &dyn empiroar_runtime::run_errors::ErrorRecorder<
        crate::entities::GwasWorkUnit,
        GwasErrorKind,
        GwasErrorPayload,
    >,
    interner: &StringInterner,
    sample_set_id: &str,
    phenotype_id: &str,
    chromosome: &str,
    mismatch: &VariantCodingMismatch,
) {
    error_ledger::record_genotype_coding_mismatch(
        recorder,
        sample_set_id,
        phenotype_id,
        chromosome,
        interner,
        mismatch,
    );
}

/// Map a Firth reprocess failure to a row-level GWAS error.
pub fn gwas_error_from_firth_reprocess(err: &FirthReprocessError) -> GwasError {
    match err {
        FirthReprocessError::CodingMismatch(mismatch) => GwasError::new(
            GwasErrorKind::GenotypeCodingMismatch,
            Some(mismatch.to_string()),
        ),
        FirthReprocessError::Other(message) => {
            GwasError::new(GwasErrorKind::FirthReprocess, Some(message.clone()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::GwasErrorLedger;
    use crate::error_ledger::NoOpGwasRecorder;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use std::sync::Arc;

    fn tier_a_flip_variant() -> ETXRoaringGenotype {
        let mut v = ETXRoaringGenotype::new("chr1:1:A:G".to_string());
        v.set_encoded_allele_flip(true);
        v
    }

    #[test]
    fn firth_reprocess_error_maps_coding_mismatch_to_gwas_error_kind() {
        let mismatch = DatasetGenotypeCoding::STANDARD
            .validate_variant(&tier_a_flip_variant())
            .expect_err("tier-A flip");
        let err = FirthReprocessError::CodingMismatch(mismatch);
        let gwas_err = gwas_error_from_firth_reprocess(&err);
        assert_eq!(gwas_err.kind(), GwasErrorKind::GenotypeCodingMismatch);
    }

    #[test]
    fn ensure_block_coding_recorded_writes_structured_ledger_payload() {
        let ledger = Arc::new(GwasErrorLedger::new(Some(GwasErrorKind::NoResultsEmitted)));
        let interner = StringInterner::new();
        let variants = vec![tier_a_flip_variant()];
        let err = ensure_block_coding_recorded(
            ledger.as_ref(),
            &interner,
            &variants,
            DatasetGenotypeCoding::STANDARD,
            "EUR",
            &["qt_BMI"],
            "chr1",
        )
        .expect_err("tier-A flip");
        assert!(err.encoded_allele_flip);

        let summary = ledger.drain_into_summary();
        assert_eq!(summary.failures.len(), 1);
        assert!(matches!(
            summary.failures[0].payload,
            GwasErrorPayload::GenotypeCodingMismatch(_)
        ));
    }

    #[test]
    fn audit_variant_block_is_noop_recorder_compatible() {
        let _ = NoOpGwasRecorder;
        let variants = vec![tier_a_flip_variant()];
        assert!(audit_variant_block(DatasetGenotypeCoding::from_metadata(true), &variants).is_ok());
    }
}
