//! `--ref-from-id` preflight validation.
//!
//! `--ref-from-id` orients REF/ALT from each variant's `chrom:pos:ref:alt` id.
//! A BIM whose column-2 values are rsIDs (or `.`/empty) has no such id: the
//! PLINK source would synthesize one from the A1/A2 columns
//! ([`empiroar_genotype_io::plink_utils::BimRecord::canonical_variant_id`]),
//! which then orients by column order — the exact failure `--ref-from-id`
//! exists to avoid. This preflight rejects such inputs up front so the
//! conversion fails before any output is written, rather than silently
//! mis-orienting.

use std::error::Error;
use std::path::Path;

use empiroar_genotype_io::plink_utils::BimRecord;

/// Validate that every BIM record carries a genuine `chrom:pos:ref:alt` id
/// usable for `--ref-from-id` orientation.
///
/// Returns `Err` naming the BIM file and the first offending raw id when any
/// record's column-2 value is not a locus-matching CPRA id. Iterates with
/// early-return on the first offender, so a rejected BIM is O(1); a fully valid
/// BIM pays a single linear pass of `chrom:pos:ref:alt` parsing.
pub(crate) fn validate_ref_from_id_bim(
    records: &[BimRecord],
    bim_path: &Path,
) -> Result<(), Box<dyn Error>> {
    if let Some(offender) = records
        .iter()
        .find(|record| !record.has_orienting_cpra_id())
    {
        return Err(format!(
            "--ref-from-id requires every BIM variant id to be a genuine \
             chrom:pos:ref:alt identifier, but {} contains '{}' (not a \
             locus-matching CPRA id). Re-export the BIM with CPRA ids, or drop \
             --ref-from-id and use --bim-ref-allele / --reference to orient \
             from the FASTA.",
            bim_path.display(),
            offender.variant_id
        )
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(variant_id: &str, position: u32) -> BimRecord {
        BimRecord {
            chrom: "chr1".to_string(),
            variant_id: variant_id.to_string(),
            genetic_distance: 0.0,
            position,
            allele1: "A".to_string(),
            allele2: "G".to_string(),
        }
    }

    #[test]
    fn all_cpra_ids_validate() {
        let records = vec![record("chr1:100:A:G", 100), record("chr1:200:C:T", 200)];
        validate_ref_from_id_bim(&records, Path::new("t.bim")).expect("all-CPRA BIM must validate");
    }

    #[test]
    fn empty_records_validate() {
        validate_ref_from_id_bim(&[], Path::new("t.bim")).expect("empty BIM must validate");
    }

    #[test]
    fn rsid_row_errors_naming_file_and_offender() {
        let records = vec![record("chr1:100:A:G", 100), record("rs98765", 200)];
        let err = validate_ref_from_id_bim(&records, Path::new("cohort.bim"))
            .expect_err("an rsID row must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("cohort.bim"),
            "error must name the BIM file: {msg}"
        );
        assert!(
            msg.contains("rs98765"),
            "error must name the offending id: {msg}"
        );
    }

    #[test]
    fn position_mismatch_row_is_rejected() {
        // Parseable CPRA id whose embedded position contradicts column 4.
        let records = vec![record("chr1:999:A:G", 100)];
        let err = validate_ref_from_id_bim(&records, Path::new("t.bim"))
            .expect_err("a locus-mismatched CPRA id must be rejected");
        assert!(err.to_string().contains("chr1:999:A:G"));
    }
}
