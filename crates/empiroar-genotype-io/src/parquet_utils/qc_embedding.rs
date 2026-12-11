//! Inline variant QC embedding at convert time (follow-up PR).
//!
//! Future work: wrap any [`GenotypeBatchSource`](super::genotype_source::GenotypeBatchSource)
//! with a decorator (mirror [`ReferenceAligningSource`](crate::convert::ReferenceAligningSource))
//! that fills [`RoarVariantInfo::variant_qc`](super::variant_info::RoarVariantInfo) using
//! orientation-aware counts before parquet serialization.

use std::error::Error;

/// Reject convert when inline QC embedding is requested but not yet implemented.
pub fn reject_if_embed_variant_qc_requested(
    embed_variant_qc: bool,
    embed_variant_qc_hwe: bool,
) -> Result<(), Box<dyn Error>> {
    if embed_variant_qc || embed_variant_qc_hwe {
        return Err(
            "inline variant_qc embedding (--embed-variant-qc) is not yet implemented; \
             omit --embed-variant-qc until a future release"
                .into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embed_variant_qc_flags_are_rejected() {
        let err = reject_if_embed_variant_qc_requested(true, false).unwrap_err();
        assert!(err.to_string().contains("not yet implemented"));

        let err = reject_if_embed_variant_qc_requested(false, true).unwrap_err();
        assert!(err.to_string().contains("not yet implemented"));

        reject_if_embed_variant_qc_requested(false, false).expect("default convert flags ok");
    }
}
