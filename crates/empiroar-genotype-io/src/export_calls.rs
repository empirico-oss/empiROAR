//! Calls decoded for export, in a type an exporter cannot obtain by forgetting.
//!
//! # The failure this exists to prevent
//!
//! ROAR stores genotypes in one of three orientations (see
//! [`empiroar_core::genotype_orientation`]): as-parquet, minor-allele-encoded
//! (Tier A), or reference-swapped (Tier B). `encoded_homs` holds **non-ALT**
//! homozygotes when `encoded_allele_flip` is set or `encoded_allele_is_alt` is
//! false. An unflipped minor-encoded row still stores ALT/ALT. An exporter that
//! reads the stored bitmaps directly therefore writes `1/1` where the truth is
//! `0/0` for every flipped or reference-swapped variant — every such call
//! inverted, no error anywhere, and a downstream association study with its
//! effect directions reversed.
//!
//! Until now the guard was a doc comment, and the encoder took three loose
//! `&Bitmap`s that a caller could fill from anywhere. [`ExportCalls`] replaces
//! that with a type: its only constructors run the decode, so an exporter that
//! skipped it has nothing to pass.
//!
//! # What this does not unify
//!
//! `--to plink` deliberately does **not** go through here, and the reason is a
//! difference in contract rather than an oversight. A `.bim` carries its own
//! A1/A2 columns, so the PLINK exporter writes each row in its *stored*
//! orientation and records which allele that was; VCF and BGEN have no such
//! column and must always emit canonical REF/ALT. The two therefore want
//! different answers from the same row, and collapsing them would mean one of
//! them silently changing its output bytes.
//!
//! The bitmaps the two paths compute do agree today — `alt_coded_for_analysis`
//! and `alt_coded_view_for_tier_a` differ only in the orientation flag they
//! leave on the returned genotype, and PLINK reads that flag from the original
//! row rather than the decoded one. Unifying them is a real simplification, but
//! it is one that has to be made with the PLINK `.bed` byte-identity fixture in
//! front of you, not as a side effect of adding a format.

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{
    DatasetGenotypeCoding, ParquetAltCoded, VariantCodingMismatch,
};

/// One variant's calls, proven to be in parquet-ALT orientation.
///
/// `encoded_homs` really are ALT homozygotes here, whatever tier the row was
/// stored in. Construction is the proof: both constructors below either run the
/// decode themselves or take a [`ParquetAltCoded`], whose own unchecked
/// constructor is private to `empiroar-core`.
#[derive(Debug, Clone, Copy)]
pub struct ExportCalls<'a> {
    genotype: &'a ETXRoaringGenotype,
}

impl<'a> ExportCalls<'a> {
    /// Decode one stored row against the dataset's coding.
    ///
    /// `source_sample_count` is the width of the **stored** cohort, not of any
    /// exported subset: a Tier-A complement is taken over stored indices, so a
    /// caller that passes the subset width here inverts hom-ref and hom-alt for
    /// every complemented row. Exporters that also filter samples should
    /// re-index *after* this call, which is what
    /// [`crate::sample_selection::SampleSelection`] is for.
    ///
    /// `scratch` is reused across rows by every caller; the decode borrows it
    /// only when the row actually needs complementing, and returns the row
    /// itself otherwise.
    pub fn decode(
        coding: DatasetGenotypeCoding,
        stored: &'a ETXRoaringGenotype,
        source_sample_count: u32,
        scratch: &'a mut ETXRoaringGenotype,
    ) -> Result<Self, VariantCodingMismatch> {
        let alt_coded = coding.alt_coded_for_analysis(stored, source_sample_count, scratch)?;
        Ok(Self {
            genotype: alt_coded.genotype(),
        })
    }

    /// Adopt calls that are already proven parquet-ALT.
    ///
    /// For a caller that decoded once and wants to export several
    /// representations of the same row without repeating the work.
    pub fn from_alt_coded(alt_coded: ParquetAltCoded<'a>) -> Self {
        Self {
            genotype: alt_coded.genotype(),
        }
    }

    /// Samples carrying exactly one copy of the ALT allele.
    pub fn hets(&self) -> &'a Bitmap {
        &self.genotype.hets
    }

    /// Samples homozygous for the ALT allele.
    pub fn alt_homs(&self) -> &'a Bitmap {
        &self.genotype.encoded_homs
    }

    /// Samples with no call.
    pub fn missings(&self) -> &'a Bitmap {
        &self.genotype.missings
    }

    /// The decoded row, for callers that need its identity or its bitmaps
    /// together.
    pub fn genotype(&self) -> &'a ETXRoaringGenotype {
        self.genotype
    }
}
