//! Parquet ALT-centric interpretation of roaring genotypes.
//!
//! The same orientation flags apply after PLINK, VCF, BGEN, PGEN, and trees
//! ingest. `encoded_homs` stores REF homozygotes, not parquet ALT homs, when
//! `encoded_allele_is_alt` is false (reference-swapped rows) or when
//! `encoded_allele_flip` is set (minor-encoded rows whose minor allele is the
//! `ref` label). User-facing storage tiers are A/B/C (see
//! `docs/user-guide/formats.md`). Count and dosage APIs resolve those tiers
//! through the orientation flags; swapped rows canonicalize into scratch for
//! harmonization and dense matrix fill.
//!
//! ## Pipeline contracts (decode vs regression allele)
//!
//! | Pipeline   | Decode to parquet-ALT (`alt_coded_for_analysis`) | Regression allele |
//! |------------|---------------------------------------------------|-------------------|
//! | GWAS BT/QT | Yes, via [`HarmonizationCoding`]                  | Stored ALT. Sparse Firth walks the rare allele and the dispatcher restores stored ALT. |
//! | WGR LOCO   | Yes, via [`fill_matrix_columns_for_dataset`]      | Stored ALT. Fixed ALT dosages for ridge. |
//!
//! WGR step-1 and GWAS step-2 both stay on stored ALT after decode. Score,
//! dense Firth, and QT fit that dosage. SPA and sparse Firth walk rare-allele
//! carriers through [`rare_allele_orientation_into`] and negate the stored-ALT
//! score or beta when that walk used the complement.

use std::fmt;

use croaring::Bitmap;

use crate::genetic_utils::ETXRoaringGenotype;

/// Parquet orientation flags for one variant row.
///
/// Owned once per oriented variant row in convert/filter/parquet pipelines and
/// mirrored onto [`ETXRoaringGenotype`] for metadata-less GWAS block decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VariantOrientation {
    pub encoded_allele_is_alt: bool,
    pub encoded_allele_flip: bool,
}

impl VariantOrientation {
    /// Provisional PLINK decode: A1 encoded as parquet ALT.
    pub const PROVISIONAL_PLINK: Self = Self {
        encoded_allele_is_alt: true,
        encoded_allele_flip: false,
    };

    /// Authoritative-ALT decode: the source file's own ALT allele is encoded as
    /// parquet ALT.
    ///
    /// Bit-identical to [`Self::PROVISIONAL_PLINK`], but the two are not
    /// interchangeable as documentation. PLINK's A1/A2 columns carry no
    /// reference/alternate meaning, so `PROVISIONAL_PLINK` names a *guess* that
    /// `--reference` may later overturn. VCF REF/ALT are definitional, so a VCF
    /// row is already in its final orientation and reference alignment has
    /// nothing to decide. Formats with authoritative alleles use this name so a
    /// reader is not misled into thinking the orientation is provisional.
    pub const ALT_ENCODED: Self = Self {
        encoded_allele_is_alt: true,
        encoded_allele_flip: false,
    };

    /// Default when `encoded_allele_is_alt` is absent (older schema).
    pub const PRE_BRANCH_ENCODED_ALLELE_IS_ALT: bool = true;

    /// Default when `encoded_allele_flip` column is absent.
    pub const DEFAULT_ENCODED_ALLELE_FLIP: bool = false;

    pub fn provisional_plink() -> Self {
        Self::PROVISIONAL_PLINK
    }

    pub fn from_parquet_columns(encoded_allele_is_alt: bool, encoded_allele_flip: bool) -> Self {
        Self {
            encoded_allele_is_alt,
            encoded_allele_flip,
        }
    }

    #[inline]
    pub fn matches_genotype(&self, genotype: &ETXRoaringGenotype) -> bool {
        genotype.encoded_allele_is_alt() == self.encoded_allele_is_alt
            && genotype.encoded_allele_flip() == self.encoded_allele_flip
    }

    #[inline]
    pub fn apply_to_genotype(&self, genotype: &mut ETXRoaringGenotype) {
        genotype.set_orientation_fields(self.encoded_allele_is_alt, self.encoded_allele_flip);
    }
}

/// Metadata and genotype orientation flags disagree for the same variant row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrientationMismatch {
    pub variant_id: String,
    pub expected: VariantOrientation,
    pub found: VariantOrientation,
}

impl OrientationMismatch {
    pub fn between(
        variant_id: impl Into<String>,
        expected: VariantOrientation,
        genotype: &ETXRoaringGenotype,
    ) -> Self {
        Self {
            variant_id: variant_id.into(),
            expected,
            found: genotype.orientation(),
        }
    }
}

impl fmt::Display for OrientationMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "variant '{}' orientation mismatch: expected is_alt={} flip={}, found is_alt={} flip={}",
            self.variant_id,
            self.expected.encoded_allele_is_alt,
            self.expected.encoded_allele_flip,
            self.found.encoded_allele_is_alt,
            self.found.encoded_allele_flip,
        )
    }
}

impl std::error::Error for OrientationMismatch {}

/// Pre-decode storage view: roaring bitmaps read through per-row orientation flags.
#[derive(Debug, Clone, Copy)]
pub struct OrientedGenotype<'a> {
    genotype: &'a ETXRoaringGenotype,
}

impl<'a> OrientedGenotype<'a> {
    /// View raw storage using orientation flags on the genotype.
    #[inline]
    pub fn from_storage(genotype: &'a ETXRoaringGenotype) -> Self {
        Self { genotype }
    }

    #[inline]
    pub fn genotype(&self) -> &'a ETXRoaringGenotype {
        self.genotype
    }

    #[inline]
    pub fn encoded_allele_is_alt(self) -> bool {
        self.genotype.encoded_allele_is_alt()
    }

    #[inline]
    pub fn orientation(self) -> VariantOrientation {
        self.genotype.orientation()
    }
}

/// Borrowed genotype view. `encoded_homs` stores parquet ALT homozygotes only
/// when the value came from [`DatasetGenotypeCoding::alt_coded_for_analysis`]
/// (or [`ParquetAltCoded::new_unchecked`] used by that path).
/// [`ParquetAltCoded::from_harmonized_genotype`] may hold regression-aligned
/// dosages after `flip_geno`; those are not parquet ALT hom labels. Use aligned
/// dosage resolution for that value.
#[derive(Debug, Clone, Copy)]
pub struct ParquetAltCoded<'a> {
    genotype: &'a ETXRoaringGenotype,
}

impl<'a> ParquetAltCoded<'a> {
    #[inline]
    pub(crate) fn new_unchecked(genotype: &'a ETXRoaringGenotype) -> Self {
        Self { genotype }
    }

    /// Harmonized genotype slot after storage-tier decode and optional cohort-minor
    /// recode. After `flip_geno`, bitmaps store regression-aligned 0/1/2 dosages
    /// (not parquet ALT hom labels); use aligned dosage resolution only.
    #[inline]
    pub fn from_harmonized_genotype(genotype: &'a ETXRoaringGenotype) -> Self {
        Self { genotype }
    }

    #[inline]
    pub fn genotype(&self) -> &'a ETXRoaringGenotype {
        self.genotype
    }
}

/// Owned genotype produced only by the decode path
/// ([`DatasetGenotypeCoding::into_alt_coded_for_analysis`] and
/// [`DatasetGenotypeCoding::into_alt_coded_for_analysis_within`]).
/// `encoded_homs` stores parquet ALT homozygotes.
#[derive(Debug, Clone)]
pub struct AltCodedGenotype {
    genotype: ETXRoaringGenotype,
}

impl AltCodedGenotype {
    #[inline]
    pub fn genotype(&self) -> &ETXRoaringGenotype {
        &self.genotype
    }

    #[inline]
    pub fn into_genotype(self) -> ETXRoaringGenotype {
        self.genotype
    }
}

/// Owned variant with storage orientation on the genotype (parquet decode path).
///
/// Prefer [`VariantOrientation`] on [`OrientedVariantRow`] in metadata-preserving
/// pipelines; this type remains for block decode that returns genotypes only.
#[derive(Debug, Clone)]
pub struct OrientedGenotypeOwned {
    pub genotype: ETXRoaringGenotype,
}

impl OrientedGenotypeOwned {
    pub fn new(genotype: ETXRoaringGenotype) -> Self {
        Self { genotype }
    }

    #[inline]
    pub fn orientation(&self) -> VariantOrientation {
        self.genotype.orientation()
    }

    pub fn as_ref(&self) -> OrientedGenotype<'_> {
        OrientedGenotype::from_storage(&self.genotype)
    }
}

impl<'a> From<&'a OrientedGenotypeOwned> for OrientedGenotype<'a> {
    fn from(value: &'a OrientedGenotypeOwned) -> Self {
        value.as_ref()
    }
}

/// Hom-ref samples in `[0, master_n_samples)` under ALT coding: complement of
/// het, alt-hom, and missing carrier bitmaps within the master universe.
///
/// Convert, export, and a full decode use this. A scoped decode must not:
/// `flip_inplace` paints every index the decoder did not materialize.
#[inline]
pub fn hom_ref_bitmap_complement_into(
    out: &mut Bitmap,
    hets: &Bitmap,
    encoded_homs: &Bitmap,
    missings: &Bitmap,
    master_n_samples: u32,
) {
    out.clear();
    out.or_inplace(hets);
    out.or_inplace(encoded_homs);
    out.or_inplace(missings);
    out.flip_inplace(0..master_n_samples);
}

/// Same complement, restricted to `universe`.
///
/// `universe` is the decoded sample set. The result is
/// `universe \ (hets ∪ encoded_homs ∪ missings)`. An index the scoped
/// decoder left absent stays absent, so a later intersection with a subset
/// of `universe` matches a full-master complement. Built by removing
/// carriers from `universe` rather than flipping `0..master_n`: a flip
/// paints every undecoded index, and a flip up to the highest in-scope
/// index still materializes the containers between sparse runs.
/// Convert and export keep [`hom_ref_bitmap_complement_into`].
#[inline]
pub fn hom_ref_bitmap_complement_within_into(
    out: &mut Bitmap,
    hets: &Bitmap,
    encoded_homs: &Bitmap,
    missings: &Bitmap,
    universe: &Bitmap,
) {
    out.clone_from(universe);
    out.andnot_inplace(hets);
    out.andnot_inplace(encoded_homs);
    out.andnot_inplace(missings);
}

/// Counts that treat the encoded-hom slot as dosage 2. Not parquet ALT when
/// the row is minor-flipped or reference-swapped; use `orientation_aware_counts`
/// for that view.
#[inline]
pub fn naive_bitmap_counts(
    genotype: &ETXRoaringGenotype,
    valid_samples: &Bitmap,
) -> (u64, u64, u64, u64) {
    let n_het = genotype.hets.and_cardinality(valid_samples);
    let n_hom_alt = genotype.encoded_homs.and_cardinality(valid_samples);
    let n_missing = genotype.missings.and_cardinality(valid_samples);
    let n_total = valid_samples.cardinality();
    (n_het, n_hom_alt, n_missing, n_total)
}

/// Parquet ALT-centric hom-het counts; swaps hom classes when orientation is Swapped.
#[inline]
pub fn orientation_aware_counts(
    genotype: &ETXRoaringGenotype,
    valid_samples: &Bitmap,
    encoded_allele_is_alt: bool,
) -> (u64, u64, u64) {
    let (n_het, n_hom_alt, n_missing, n_total) = naive_bitmap_counts(genotype, valid_samples);
    let n_not_missing = n_total.saturating_sub(n_missing);
    let (n_hom_alt, n_hom_ref) = if encoded_allele_is_alt {
        (
            n_hom_alt,
            n_not_missing
                .saturating_sub(n_hom_alt)
                .saturating_sub(n_het),
        )
    } else {
        (
            n_not_missing
                .saturating_sub(n_hom_alt)
                .saturating_sub(n_het),
            n_hom_alt,
        )
    };
    (n_het, n_hom_alt, n_hom_ref)
}

/// Rare-allele orientation for a regression that linearizes the common allele.
///
/// SPA and sparse Firth both need this. Mean dosage above 1 means stored ALT
/// is common on `universe`, so the exact carriers are the REF homozygotes
/// (`dosage` 2 on `g' = 2 - g`) and a missing call is imputed at `2 - mean`.
/// Otherwise the exact carriers are the stored ALT homozygotes and a missing
/// call is imputed at `mean`. Hets stay dosage 1 either way. The caller keeps
/// its own score or beta negation.
///
/// `universe` is the caller's regression set. SPA passes the tested cohort.
/// Sparse Firth passes the nonzero-weight mask. This function does not pick
/// one. The complement is `universe \ (hets ∪ ALT homs ∪ missing)`, so it
/// does not materialize samples outside that set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RareAlleleOrientation {
    /// Stored ALT is the common allele on `universe`.
    pub alt_is_major: bool,
    /// Mean stored-ALT dosage on `universe`, missing excluded.
    pub mean_dosage: f64,
    /// Dosage of a homozygote in the rare-allele orientation. Always 2.
    pub hom_dosage: f64,
    /// Imputed dosage of a missing call in that orientation.
    pub missing_dosage: f64,
}

/// Fill `rare_homs` with the homozygotes of the rare allele inside `universe`.
///
/// Both branches are already restricted to `universe`. ALT-minor intersects
/// stored ALT homs with it. ALT-major writes the REF complement inside it.
/// Returns the orientation the dosages and the score negation must share.
/// Does not allocate a second bitmap.
#[inline]
pub fn rare_allele_orientation_into(
    rare_homs: &mut Bitmap,
    hets: &Bitmap,
    encoded_homs: &Bitmap,
    missings: &Bitmap,
    universe: &Bitmap,
) -> RareAlleleOrientation {
    let n_alt_hom = encoded_homs.and_cardinality(universe) as f64;
    let n_het = hets.and_cardinality(universe) as f64;
    let n_missing = missings.and_cardinality(universe) as f64;
    let n_universe = universe.cardinality() as f64;
    let mean_dosage = mean_alt_coded_dosage_from_counts(n_alt_hom, n_het, n_missing, n_universe);
    let alt_is_major = mean_dosage > 1.0;
    if alt_is_major {
        hom_ref_bitmap_complement_within_into(rare_homs, hets, encoded_homs, missings, universe);
    } else {
        rare_homs.clone_from(encoded_homs);
        rare_homs.and_inplace(universe);
    }
    RareAlleleOrientation {
        alt_is_major,
        mean_dosage,
        hom_dosage: 2.0,
        missing_dosage: if alt_is_major {
            2.0 - mean_dosage
        } else {
            mean_dosage
        },
    }
}

/// Mean parquet-ALT-coded dosage on valid samples (0/1/2), missing excluded from denominator.
#[inline]
pub fn mean_alt_coded_dosage_from_counts(
    n_hom_alt: f64,
    n_het: f64,
    n_missing: f64,
    n_total: f64,
) -> f64 {
    let n_non_missing = (n_total - n_missing).max(0.0);
    if n_non_missing > 0.0 {
        (2.0 * n_hom_alt + n_het) / n_non_missing
    } else {
        0.0
    }
}

#[inline]
pub fn mean_alt_coded_dosage(
    genotype: &ETXRoaringGenotype,
    valid_samples: &Bitmap,
    encoded_allele_is_alt: bool,
) -> f64 {
    let (n_het, n_hom_alt, _) =
        orientation_aware_counts(genotype, valid_samples, encoded_allele_is_alt);
    let n_missing = genotype.missings.and_cardinality(valid_samples) as f64;
    let n_total = valid_samples.cardinality() as f64;
    mean_alt_coded_dosage_from_counts(n_hom_alt as f64, n_het as f64, n_missing, n_total)
}

#[inline]
pub fn mean_alt_coded_dosage_oriented(
    oriented: OrientedGenotype<'_>,
    valid_samples: &Bitmap,
) -> f64 {
    mean_alt_coded_dosage(
        oriented.genotype(),
        valid_samples,
        oriented.encoded_allele_is_alt(),
    )
}

/// Mean parquet-ALT dosage on valid samples after storage-tier decode.
#[inline]
pub fn mean_alt_coded_dosage_parquet_alt(
    parquet_alt: ParquetAltCoded<'_>,
    valid_samples: &Bitmap,
) -> f64 {
    mean_alt_coded_dosage(parquet_alt.genotype(), valid_samples, true)
}

/// Resolve parquet-ALT dosage for one sample; mean-imputes missing calls.
#[inline(always)]
pub fn resolve_alt_dosage_from_bitmaps(
    alt_hom: &Bitmap,
    het: &Bitmap,
    missing: &Bitmap,
    sample_idx: u32,
    mean_genotype: f64,
    encoded_allele_is_alt: bool,
) -> f64 {
    if encoded_allele_is_alt {
        resolve_alt_dosage_aligned(alt_hom, het, missing, sample_idx, mean_genotype)
    } else {
        resolve_alt_dosage_swapped(alt_hom, het, missing, sample_idx, mean_genotype)
    }
}

#[inline(always)]
fn resolve_alt_dosage_aligned(
    alt_hom: &Bitmap,
    het: &Bitmap,
    missing: &Bitmap,
    sample_idx: u32,
    mean_genotype: f64,
) -> f64 {
    if alt_hom.contains(sample_idx) {
        2.0
    } else if het.contains(sample_idx) {
        1.0
    } else if missing.contains(sample_idx) {
        mean_genotype
    } else {
        0.0
    }
}

#[inline(always)]
fn resolve_alt_dosage_swapped(
    ref_hom: &Bitmap,
    het: &Bitmap,
    missing: &Bitmap,
    sample_idx: u32,
    mean_genotype: f64,
) -> f64 {
    if ref_hom.contains(sample_idx) {
        0.0
    } else if het.contains(sample_idx) {
        1.0
    } else if missing.contains(sample_idx) {
        mean_genotype
    } else {
        2.0
    }
}

#[inline(always)]
pub fn resolve_alt_dosage(
    oriented: OrientedGenotype<'_>,
    sample_idx: u32,
    mean_genotype: f64,
) -> f64 {
    resolve_alt_dosage_from_bitmaps(
        &oriented.genotype().encoded_homs,
        &oriented.genotype().hets,
        &oriented.genotype().missings,
        sample_idx,
        mean_genotype,
        oriented.encoded_allele_is_alt(),
    )
}

/// Resolve parquet-ALT dosage for one sample after storage-tier decode.
#[inline(always)]
pub fn resolve_alt_dosage_parquet_alt(
    parquet_alt: ParquetAltCoded<'_>,
    sample_idx: u32,
    mean_genotype: f64,
) -> f64 {
    resolve_alt_dosage_aligned(
        &parquet_alt.genotype().encoded_homs,
        &parquet_alt.genotype().hets,
        &parquet_alt.genotype().missings,
        sample_idx,
        mean_genotype,
    )
}

/// Fill a dense column with parquet-ALT dosages after storage-tier decode.
pub fn fill_alt_coded_column_sparse(
    column: &mut ndarray::ArrayViewMut1<'_, f64>,
    parquet_alt: ParquetAltCoded<'_>,
    n_samples: usize,
) {
    let genotype = parquet_alt.genotype();
    let n_het = genotype.hets.cardinality() as usize;
    let n_hom_alt = genotype.encoded_homs.cardinality() as usize;
    let n_missing = genotype.missings.cardinality() as usize;
    let mean = mean_alt_coded_dosage_from_counts(
        n_hom_alt as f64,
        n_het as f64,
        n_missing as f64,
        n_samples as f64,
    );
    fill_aligned_column_sparse(column, genotype, n_samples, mean);
}

/// Resolve storage-tier genotypes to parquet-ALT-coded bitmaps for harmonization and counts.
///
/// Tier A decodes minor-encoded storage solely from `encoded_allele_flip`; swapped
/// non-minor rows (`encoded_allele_is_alt=false`) canonicalize from their stored
/// orientation. Aligned Tier B/C and Tier A without flip return `variant` without cloning.
#[inline]
pub(crate) fn alt_coded_variant_for_analysis<'a>(
    variant: &'a ETXRoaringGenotype,
    coding: DatasetGenotypeCoding,
    master_n_samples: u32,
    scratch: &'a mut ETXRoaringGenotype,
) -> &'a ETXRoaringGenotype {
    if !coding.requires_alt_complement(variant) {
        return variant;
    }

    if coding.minor_allele_encoded() {
        alt_coded_view_for_tier_a(variant, true, master_n_samples, scratch);
        scratch
    } else {
        canonicalize_to_parquet_alt_into(variant, false, master_n_samples, scratch);
        scratch
    }
}

/// [`alt_coded_variant_for_analysis`] against a decoded sample universe.
///
/// A full decode passes a universe of `0..master_n_samples` and matches the
/// master complement. A scoped decode passes the containers it materialized.
/// An absent index stays absent instead of becoming hom-alt.
#[inline]
pub(crate) fn alt_coded_variant_for_analysis_within<'a>(
    variant: &'a ETXRoaringGenotype,
    coding: DatasetGenotypeCoding,
    universe: &Bitmap,
    scratch: &'a mut ETXRoaringGenotype,
) -> &'a ETXRoaringGenotype {
    if !coding.requires_alt_complement(variant) {
        return variant;
    }

    if coding.minor_allele_encoded() {
        alt_coded_view_for_tier_a_within(variant, true, universe, scratch);
        scratch
    } else {
        canonicalize_to_parquet_alt_within(variant, false, universe, scratch);
        scratch
    }
}

/// Dense matrix fill strategy derived once from dataset `metadata.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatrixFillPolicy {
    /// Storage bitmaps are parquet-ALT; no per-row orientation decode in the hot loop.
    #[default]
    DirectStorage,
    /// Per-row orientation columns may require decode before densification.
    OrientationAware,
}

/// Dataset-level genotype storage contract from `metadata.json`.
///
/// Owned by the GWAS processor and threaded into harmonization so per-row
/// `encoded_allele_flip` is decoded against a single source of truth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DatasetGenotypeCoding {
    minor_allele_encoded: bool,
    reference_used: bool,
}

impl DatasetGenotypeCoding {
    pub const STANDARD: Self = Self {
        minor_allele_encoded: false,
        reference_used: false,
    };

    pub fn from_metadata(minor_allele_encoded: bool) -> Self {
        Self {
            minor_allele_encoded,
            reference_used: false,
        }
    }

    pub fn from_dataset_metadata(minor_allele_encoded: bool, reference_used: bool) -> Self {
        Self {
            minor_allele_encoded,
            reference_used,
        }
    }

    #[inline]
    pub fn minor_allele_encoded(self) -> bool {
        self.minor_allele_encoded
    }

    #[inline]
    pub fn reference_used(self) -> bool {
        self.reference_used
    }

    /// Whether storage bitmaps must be complemented to reach parquet-ALT coding.
    ///
    /// This is the per-locus predicate for whether the encoded-hom slot differs
    /// from the original ALT allele: `true` for a minor-encoded row whose
    /// encoding flipped the allele, or a reference-aligned row whose stored slot
    /// is not the ALT. Consumers that only need the covariance sign (e.g. the LD
    /// engine's `r_signed` / `dprime_signed`) use this to re-reference an
    /// ALT-slot sign to the original ALT via
    /// [`LdSign::alt_referenced`](crate::roaring_bit_counts::LdSign::alt_referenced)
    /// without materializing the complemented bitmaps.
    #[inline]
    pub fn requires_alt_complement(self, genotype: &ETXRoaringGenotype) -> bool {
        if self.minor_allele_encoded() {
            genotype.encoded_allele_flip()
        } else {
            !genotype.encoded_allele_is_alt()
        }
    }

    /// Whether densification can use storage bitmaps directly (no orientation decode).
    #[inline]
    pub fn fill_policy(self) -> MatrixFillPolicy {
        if self.minor_allele_encoded || self.reference_used {
            MatrixFillPolicy::OrientationAware
        } else {
            MatrixFillPolicy::DirectStorage
        }
    }

    /// Tier-A `encoded_allele_flip` rows require `minor_allele_encoded=true` on the dataset.
    pub fn validate_variant(
        &self,
        variant: &ETXRoaringGenotype,
    ) -> Result<(), VariantCodingMismatch> {
        if variant.encoded_allele_flip() && !self.minor_allele_encoded() {
            return Err(VariantCodingMismatch {
                variant_id: variant.variant_id.clone(),
                encoded_allele_flip: variant.encoded_allele_flip(),
                minor_allele_encoded: self.minor_allele_encoded(),
            });
        }
        Ok(())
    }

    /// Fail fast when block storage flags contradict dataset metadata.
    pub fn audit_variant_block(
        self,
        variants: &[ETXRoaringGenotype],
    ) -> Result<(), VariantCodingMismatch> {
        if self.minor_allele_encoded() {
            return Ok(());
        }
        for variant in variants {
            self.validate_variant(variant)?;
        }
        Ok(())
    }

    /// Decode storage tiers to parquet-ALT bitmaps after [`Self::validate_variant`].
    pub fn alt_coded_for_analysis<'a>(
        &self,
        variant: &'a ETXRoaringGenotype,
        master_n_samples: u32,
        scratch: &'a mut ETXRoaringGenotype,
    ) -> Result<ParquetAltCoded<'a>, VariantCodingMismatch> {
        self.validate_variant(variant)?;
        Ok(ParquetAltCoded::new_unchecked(
            alt_coded_variant_for_analysis(variant, *self, master_n_samples, scratch),
        ))
    }

    /// [`Self::alt_coded_for_analysis`] restricted to a decoded sample universe.
    ///
    /// GWAS passes the sample-set union when the block was decoded under that
    /// scope. A full decode passes `0..master_n_samples`.
    pub fn alt_coded_for_analysis_within<'a>(
        &self,
        variant: &'a ETXRoaringGenotype,
        universe: &Bitmap,
        scratch: &'a mut ETXRoaringGenotype,
    ) -> Result<ParquetAltCoded<'a>, VariantCodingMismatch> {
        self.validate_variant(variant)?;
        Ok(ParquetAltCoded::new_unchecked(
            alt_coded_variant_for_analysis_within(variant, *self, universe, scratch),
        ))
    }

    /// Consume a storage-oriented genotype and return parquet-ALT-coded bitmaps.
    ///
    /// Variants that already use parquet-ALT coding are returned without cloning.
    pub fn into_alt_coded_for_analysis(
        self,
        mut variant: ETXRoaringGenotype,
        master_n_samples: u32,
    ) -> Result<AltCodedGenotype, VariantCodingMismatch> {
        self.validate_variant(&variant)?;
        if !variant_needs_alt_coded_decode(&variant, self) {
            variant.set_orientation_fields(true, false);
            return Ok(AltCodedGenotype { genotype: variant });
        }

        let mut decoded = ETXRoaringGenotype::new(variant.variant_id.clone());
        alt_coded_variant_for_analysis(&variant, self, master_n_samples, &mut decoded);
        Ok(AltCodedGenotype { genotype: decoded })
    }

    /// [`Self::into_alt_coded_for_analysis`] against a decoded sample universe.
    ///
    /// The caller owns every returned row, so it cannot borrow one scratch
    /// across the batch. A row that needs no complement is returned as-is. A
    /// flipped row complements once, into the row it returns.
    pub fn into_alt_coded_for_analysis_within(
        self,
        mut variant: ETXRoaringGenotype,
        universe: &Bitmap,
    ) -> Result<AltCodedGenotype, VariantCodingMismatch> {
        self.validate_variant(&variant)?;
        if !variant_needs_alt_coded_decode(&variant, self) {
            variant.set_orientation_fields(true, false);
            return Ok(AltCodedGenotype { genotype: variant });
        }

        let mut decoded = ETXRoaringGenotype::new(variant.variant_id.clone());
        let view = alt_coded_variant_for_analysis_within(&variant, self, universe, &mut decoded);
        debug_assert!(!std::ptr::eq(view, &variant));
        Ok(AltCodedGenotype { genotype: decoded })
    }
}

/// Whether [`alt_coded_variant_for_analysis`] must canonicalize storage before densification.
///
/// Aligned Tier-B rows on a [`DatasetGenotypeCoding::STANDARD`] dataset return false so
/// legacy blocks keep the direct-storage fast path from dataset-level fill policy.
#[inline]
pub(crate) fn variant_needs_alt_coded_decode(
    variant: &ETXRoaringGenotype,
    coding: DatasetGenotypeCoding,
) -> bool {
    coding.requires_alt_complement(variant)
}

/// True when any row in the block requires per-variant decode under [`coding`].
#[inline]
pub(crate) fn block_has_variant_needing_alt_coded_decode(
    variants: &[ETXRoaringGenotype],
    coding: DatasetGenotypeCoding,
) -> bool {
    variants
        .iter()
        .any(|variant| variant_needs_alt_coded_decode(variant, coding))
}

impl From<bool> for DatasetGenotypeCoding {
    fn from(minor_allele_encoded: bool) -> Self {
        Self::from_metadata(minor_allele_encoded)
    }
}

/// Per-row storage flags are inconsistent with dataset-level coding metadata.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VariantCodingMismatch {
    pub variant_id: String,
    pub encoded_allele_flip: bool,
    pub minor_allele_encoded: bool,
}

impl std::fmt::Display for VariantCodingMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "variant '{}' has encoded_allele_flip={} but dataset minor_allele_encoded={}",
            self.variant_id, self.encoded_allele_flip, self.minor_allele_encoded
        )
    }
}

impl std::error::Error for VariantCodingMismatch {}

/// GWAS harmonization seam: dataset coding plus per-cohort analysis parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HarmonizationCoding {
    dataset: DatasetGenotypeCoding,
    master_n_samples: u32,
}

impl HarmonizationCoding {
    pub fn new(dataset: DatasetGenotypeCoding, master_n_samples: u32) -> Self {
        Self {
            dataset,
            master_n_samples,
        }
    }

    pub fn dataset(&self) -> DatasetGenotypeCoding {
        self.dataset
    }

    pub fn master_n_samples(&self) -> u32 {
        self.master_n_samples
    }
}

/// Fill one dense column after decoding storage tiers to parquet-ALT bitmaps.
#[inline]
pub(crate) fn fill_alt_coded_column_decoded(
    column: &mut ndarray::ArrayViewMut1<'_, f64>,
    variant: &ETXRoaringGenotype,
    n_samples: usize,
    coding: DatasetGenotypeCoding,
    master_n_samples: u32,
    scratch: &mut ETXRoaringGenotype,
) -> Result<(), VariantCodingMismatch> {
    let parquet_alt = coding.alt_coded_for_analysis(variant, master_n_samples, scratch)?;
    fill_alt_coded_column_sparse(column, parquet_alt, n_samples);
    Ok(())
}

/// Fill one dense column from storage bitmaps (parquet-ALT layout).
///
/// Caller must pre-zero the column (typically via a pre-zeroed matrix).
#[inline]
pub(crate) fn fill_storage_column_sparse(
    column: &mut ndarray::ArrayViewMut1<'_, f64>,
    variant: &ETXRoaringGenotype,
    n_samples: usize,
) {
    let n_alt_hom = variant.encoded_homs.cardinality() as f64;
    let n_het = variant.hets.cardinality() as f64;
    let n_missing = variant.missings.cardinality() as usize;
    let n_non_missing = n_samples.saturating_sub(n_missing);
    let mean = if n_non_missing > 0 {
        (2.0 * n_alt_hom + n_het) / n_non_missing as f64
    } else {
        0.0
    };

    for sample_idx in variant.hets.iter() {
        let idx = sample_idx as usize;
        if idx < n_samples {
            column[idx] = 1.0;
        }
    }
    for sample_idx in variant.encoded_homs.iter() {
        let idx = sample_idx as usize;
        if idx < n_samples {
            column[idx] = 2.0;
        }
    }
    for sample_idx in variant.missings.iter() {
        let idx = sample_idx as usize;
        if idx < n_samples {
            column[idx] = mean;
        }
    }
}

/// Fill all columns from storage bitmaps without orientation decode.
///
/// Caller must pre-zero `matrix` (`get_pooled_matrix`, `Array2::zeros`).
pub(crate) fn fill_matrix_direct_storage(
    matrix: &mut ndarray::Array2<f64>,
    variants: &[ETXRoaringGenotype],
    n_samples: usize,
) {
    debug_assert_eq!(matrix.nrows(), n_samples);
    debug_assert_eq!(matrix.ncols(), variants.len());

    let should_parallel = n_samples >= 10_000 && variants.len() >= 128;
    if should_parallel {
        use ndarray::Axis;
        use rayon::prelude::*;

        matrix
            .axis_iter_mut(Axis(1))
            .into_par_iter()
            .zip(variants.par_iter())
            .for_each(|(mut column, variant)| {
                fill_storage_column_sparse(&mut column, variant, n_samples);
            });
    } else {
        for (mut column, variant) in matrix.axis_iter_mut(ndarray::Axis(1)).zip(variants.iter()) {
            fill_storage_column_sparse(&mut column, variant, n_samples);
        }
    }
}

/// Fill all columns with per-row orientation decode (Tier-A / reference-swapped rows).
///
/// Caller must pre-zero `matrix`.
pub(crate) fn fill_matrix_orientation_aware(
    matrix: &mut ndarray::Array2<f64>,
    variants: &[ETXRoaringGenotype],
    coding: DatasetGenotypeCoding,
    master_n_samples: u32,
) -> Result<(), VariantCodingMismatch> {
    let n_samples = matrix.nrows();
    debug_assert_eq!(matrix.ncols(), variants.len());

    coding.audit_variant_block(variants)?;

    let should_parallel = n_samples >= 10_000 && variants.len() >= 128;
    if should_parallel {
        use ndarray::Axis;
        use rayon::prelude::*;
        use std::cell::RefCell;

        thread_local! {
            static MATRIX_FILL_SCRATCH: RefCell<ETXRoaringGenotype> =
                RefCell::new(ETXRoaringGenotype::new(String::new()));
        }

        matrix
            .axis_iter_mut(Axis(1))
            .into_par_iter()
            .zip(variants.par_iter())
            .for_each(|(mut column, variant)| {
                MATRIX_FILL_SCRATCH.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    fill_alt_coded_column_decoded(
                        &mut column,
                        variant,
                        n_samples,
                        coding,
                        master_n_samples,
                        &mut scratch,
                    )
                    .expect("block audit guarantees per-row coding validity");
                });
            });
    } else {
        let mut scratch = ETXRoaringGenotype::new(String::new());
        for (mut column, variant) in matrix.axis_iter_mut(ndarray::Axis(1)).zip(variants.iter()) {
            fill_alt_coded_column_decoded(
                &mut column,
                variant,
                n_samples,
                coding,
                master_n_samples,
                &mut scratch,
            )?;
        }
    }

    Ok(())
}

/// Per-column fill: direct storage for aligned rows, decode for Swapped / Tier-A rows.
///
/// Used when dataset metadata selects [`MatrixFillPolicy::DirectStorage`] but the block
/// contains rows that GWAS would still decode via [`alt_coded_variant_for_analysis`].
pub(crate) fn fill_matrix_block_mixed(
    matrix: &mut ndarray::Array2<f64>,
    variants: &[ETXRoaringGenotype],
    coding: DatasetGenotypeCoding,
    master_n_samples: u32,
) -> Result<(), VariantCodingMismatch> {
    let n_samples = matrix.nrows();
    debug_assert_eq!(matrix.ncols(), variants.len());

    coding.audit_variant_block(variants)?;

    let should_parallel = n_samples >= 10_000 && variants.len() >= 128;
    if should_parallel {
        use ndarray::Axis;
        use rayon::prelude::*;
        use std::cell::RefCell;

        thread_local! {
            static MATRIX_FILL_SCRATCH: RefCell<ETXRoaringGenotype> =
                RefCell::new(ETXRoaringGenotype::new(String::new()));
        }

        matrix
            .axis_iter_mut(Axis(1))
            .into_par_iter()
            .zip(variants.par_iter())
            .for_each(|(mut column, variant)| {
                if variant_needs_alt_coded_decode(variant, coding) {
                    MATRIX_FILL_SCRATCH.with(|cell| {
                        let mut scratch = cell.borrow_mut();
                        fill_alt_coded_column_decoded(
                            &mut column,
                            variant,
                            n_samples,
                            coding,
                            master_n_samples,
                            &mut scratch,
                        )
                        .expect("block audit guarantees per-row coding validity");
                    });
                } else {
                    fill_storage_column_sparse(&mut column, variant, n_samples);
                }
            });
    } else {
        let mut scratch = ETXRoaringGenotype::new(String::new());
        for (mut column, variant) in matrix.axis_iter_mut(ndarray::Axis(1)).zip(variants.iter()) {
            if variant_needs_alt_coded_decode(variant, coding) {
                fill_alt_coded_column_decoded(
                    &mut column,
                    variant,
                    n_samples,
                    coding,
                    master_n_samples,
                    &mut scratch,
                )?;
            } else {
                fill_storage_column_sparse(&mut column, variant, n_samples);
            }
        }
    }

    Ok(())
}

/// Fill all columns of a dense matrix with parquet-ALT dosages for one variant block.
///
/// Dispatches on [`DatasetGenotypeCoding::fill_policy`]. Caller must pre-zero `matrix`.
pub fn fill_matrix_columns_for_dataset(
    matrix: &mut ndarray::Array2<f64>,
    variants: &[ETXRoaringGenotype],
    coding: DatasetGenotypeCoding,
    master_n_samples: u32,
) -> Result<(), VariantCodingMismatch> {
    let n_samples = matrix.nrows();
    debug_assert_eq!(matrix.ncols(), variants.len());

    match coding.fill_policy() {
        MatrixFillPolicy::DirectStorage => {
            if block_has_variant_needing_alt_coded_decode(variants, coding) {
                fill_matrix_block_mixed(matrix, variants, coding, master_n_samples)
            } else {
                coding.audit_variant_block(variants)?;
                fill_matrix_direct_storage(matrix, variants, n_samples);
                Ok(())
            }
        }
        MatrixFillPolicy::OrientationAware => {
            fill_matrix_orientation_aware(matrix, variants, coding, master_n_samples)
        }
    }
}

#[inline]
fn fill_aligned_column_sparse(
    column: &mut ndarray::ArrayViewMut1<'_, f64>,
    genotype: &ETXRoaringGenotype,
    n_samples: usize,
    mean: f64,
) {
    for sample_idx in genotype.hets.iter() {
        let idx = sample_idx as usize;
        if idx < n_samples {
            column[idx] = 1.0;
        }
    }
    for sample_idx in genotype.encoded_homs.iter() {
        let idx = sample_idx as usize;
        if idx < n_samples {
            column[idx] = 2.0;
        }
    }
    for sample_idx in genotype.missings.iter() {
        let idx = sample_idx as usize;
        if idx < n_samples {
            column[idx] = mean;
        }
    }
}

/// Make `encoded_homs` store parquet ALT homozygotes (no-op when already aligned).
///
/// Complements `0..master_n_samples`. A scoped decode uses
/// [`canonicalize_to_parquet_alt_within`] so an undecoded index stays absent.
pub(crate) fn canonicalize_to_parquet_alt_into(
    variant: &ETXRoaringGenotype,
    encoded_allele_is_alt: bool,
    master_n_samples: u32,
    out: &mut ETXRoaringGenotype,
) {
    out.variant_id.clear();
    out.variant_id.push_str(&variant.variant_id);
    out.missings.clone_from(&variant.missings);
    out.hets.clone_from(&variant.hets);
    out.set_encoded_allele_is_alt(true);
    if encoded_allele_is_alt {
        out.encoded_homs.clone_from(&variant.encoded_homs);
    } else {
        hom_ref_bitmap_complement_into(
            &mut out.encoded_homs,
            &variant.hets,
            &variant.encoded_homs,
            &variant.missings,
            master_n_samples,
        );
    }
}

/// [`canonicalize_to_parquet_alt_into`] against a decoded sample universe.
pub(crate) fn canonicalize_to_parquet_alt_within(
    variant: &ETXRoaringGenotype,
    encoded_allele_is_alt: bool,
    universe: &Bitmap,
    out: &mut ETXRoaringGenotype,
) {
    out.variant_id.clear();
    out.variant_id.push_str(&variant.variant_id);
    out.missings.clone_from(&variant.missings);
    out.hets.clone_from(&variant.hets);
    out.set_encoded_allele_is_alt(true);
    if encoded_allele_is_alt {
        out.encoded_homs.clone_from(&variant.encoded_homs);
    } else {
        hom_ref_bitmap_complement_within_into(
            &mut out.encoded_homs,
            &variant.hets,
            &variant.encoded_homs,
            &variant.missings,
            universe,
        );
    }
}

/// Label-based allele counts on `valid_samples` (ref/alt MAC from stored labels).
#[inline]
pub(crate) fn label_allele_counts(
    genotype: &ETXRoaringGenotype,
    valid_samples: &Bitmap,
    encoded_allele_is_alt: bool,
) -> (u64, u64, u64) {
    let (n_het, n_hom_alt, n_hom_ref) =
        orientation_aware_counts(genotype, valid_samples, encoded_allele_is_alt);
    let ac_alt = 2 * n_hom_alt + n_het;
    let ac_ref = 2 * n_hom_ref + n_het;
    (ac_alt, ac_ref, n_het)
}

/// Whether convert-time hom-complement is required so `encoded_homs` stores
/// full-cohort minor homozygotes. Tie on MAC keeps `alt` as minor (no flip).
#[inline]
pub(crate) fn desired_encoded_allele_flip(
    genotype: &ETXRoaringGenotype,
    valid_samples: &Bitmap,
    encoded_allele_is_alt: bool,
) -> bool {
    let (ac_alt, ac_ref, _) = label_allele_counts(genotype, valid_samples, encoded_allele_is_alt);
    let n_non_missing = valid_samples
        .cardinality()
        .saturating_sub(genotype.missings.and_cardinality(valid_samples));
    desired_flip_from_alt_coded_counts(ac_alt, ac_ref, n_non_missing)
}

fn desired_flip_from_alt_coded_counts(ac_alt: u64, ac_ref: u64, n_non_missing: u64) -> bool {
    if n_non_missing == 0 || ac_alt == 0 || ac_ref == 0 {
        return false;
    }
    if ac_ref == ac_alt {
        return false;
    }
    ac_ref < ac_alt
}

/// Minor-encode bitmaps for storage: complement only when ref is the minor allele.
/// Returns `encoded_allele_flip`. Does not relabel ref/alt strings.
pub fn encode_to_minor_allele_into(
    variant: &ETXRoaringGenotype,
    encoded_allele_is_alt: bool,
    current_encoded_allele_flip: Option<bool>,
    master_n_samples: u32,
    out: &mut ETXRoaringGenotype,
) -> bool {
    let valid = Bitmap::from_range(0..master_n_samples);

    if let Some(current_flip) = current_encoded_allele_flip {
        // Tier A re-convert: storage is already minor-encoded; preserve flip and bitmaps.
        out.variant_id.clear();
        out.variant_id.push_str(&variant.variant_id);
        out.missings.clone_from(&variant.missings);
        out.hets.clone_from(&variant.hets);
        out.encoded_homs.clone_from(&variant.encoded_homs);
        out.set_encoded_allele_is_alt(encoded_allele_is_alt);
        return current_flip;
    }

    let desired_flip = desired_encoded_allele_flip(variant, &valid, encoded_allele_is_alt);

    out.variant_id.clear();
    out.variant_id.push_str(&variant.variant_id);
    out.missings.clone_from(&variant.missings);
    out.hets.clone_from(&variant.hets);
    out.set_encoded_allele_is_alt(encoded_allele_is_alt);

    let needs_complement = match (encoded_allele_is_alt, desired_flip) {
        (true, false) => false,
        (true, true) => true,
        (false, false) => true,
        (false, true) => false,
    };

    if needs_complement {
        hom_ref_bitmap_complement_into(
            &mut out.encoded_homs,
            &variant.hets,
            &variant.encoded_homs,
            &variant.missings,
            master_n_samples,
        );
    } else {
        out.encoded_homs.clone_from(&variant.encoded_homs);
    }
    desired_flip
}

/// Map Tier-A minor-encoded storage bitmaps to parquet-ALT-coded dosage view.
///
/// Complements `0..master_n_samples`. A scoped decode uses
/// [`alt_coded_view_for_tier_a_within`].
pub fn alt_coded_view_for_tier_a(
    variant: &ETXRoaringGenotype,
    encoded_allele_flip: bool,
    master_n_samples: u32,
    out: &mut ETXRoaringGenotype,
) {
    out.variant_id.clear();
    out.variant_id.push_str(&variant.variant_id);
    out.missings.clone_from(&variant.missings);
    out.hets.clone_from(&variant.hets);
    out.set_encoded_allele_is_alt(true);
    if encoded_allele_flip {
        hom_ref_bitmap_complement_into(
            &mut out.encoded_homs,
            &variant.hets,
            &variant.encoded_homs,
            &variant.missings,
            master_n_samples,
        );
    } else {
        out.encoded_homs.clone_from(&variant.encoded_homs);
    }
}

/// [`alt_coded_view_for_tier_a`] against a decoded sample universe.
///
/// A flipped row's hom-alt class is `universe` minus the three stored
/// bitmaps. Indices outside `universe` stay unset.
pub fn alt_coded_view_for_tier_a_within(
    variant: &ETXRoaringGenotype,
    encoded_allele_flip: bool,
    universe: &Bitmap,
    out: &mut ETXRoaringGenotype,
) {
    out.variant_id.clear();
    out.variant_id.push_str(&variant.variant_id);
    out.missings.clone_from(&variant.missings);
    out.hets.clone_from(&variant.hets);
    out.set_encoded_allele_is_alt(true);
    if encoded_allele_flip {
        hom_ref_bitmap_complement_within_into(
            &mut out.encoded_homs,
            &variant.hets,
            &variant.encoded_homs,
            &variant.missings,
            universe,
        );
    } else {
        out.encoded_homs.clone_from(&variant.encoded_homs);
    }
}

/// Label-based hom-het counts for MAC/MAF filters on the active sample set.
/// On Tier A, decodes minor-encoded storage to alt-coded view first.
pub fn minor_allele_counts_for_sample_set(
    genotype: &ETXRoaringGenotype,
    valid_samples: &Bitmap,
    encoded_allele_is_alt: bool,
    minor_allele_encoded: bool,
    master_n_samples: u32,
    scratch: &mut ETXRoaringGenotype,
) -> (u64, u64, u64) {
    if minor_allele_encoded {
        let coding = DatasetGenotypeCoding::from_metadata(minor_allele_encoded);
        let decoded = alt_coded_variant_for_analysis(genotype, coding, master_n_samples, scratch);
        orientation_aware_counts(decoded, valid_samples, true)
    } else {
        orientation_aware_counts(genotype, valid_samples, encoded_allele_is_alt)
    }
}

/// [`minor_allele_counts_for_sample_set`] against a decoded sample universe.
///
/// `valid_samples` must be a subset of `universe`. A flipped Tier-A row then
/// counts the same hom-alt class a full-master complement would, without
/// painting indices the decoder left absent.
pub fn minor_allele_counts_for_sample_set_within(
    genotype: &ETXRoaringGenotype,
    valid_samples: &Bitmap,
    encoded_allele_is_alt: bool,
    minor_allele_encoded: bool,
    universe: &Bitmap,
    scratch: &mut ETXRoaringGenotype,
) -> (u64, u64, u64) {
    if minor_allele_encoded {
        let coding = DatasetGenotypeCoding::from_metadata(minor_allele_encoded);
        let decoded = alt_coded_variant_for_analysis_within(genotype, coding, universe, scratch);
        orientation_aware_counts(decoded, valid_samples, true)
    } else {
        orientation_aware_counts(genotype, valid_samples, encoded_allele_is_alt)
    }
}

/// Sample-set minor allele count (MAC) from label strings, not the storage slot.
pub fn minor_allele_mac_for_sample_set(
    genotype: &ETXRoaringGenotype,
    valid_samples: &Bitmap,
    encoded_allele_is_alt: bool,
    minor_allele_encoded: bool,
    master_n_samples: u32,
    scratch: &mut ETXRoaringGenotype,
) -> u32 {
    let (n_het, n_hom_alt, n_hom_ref) = minor_allele_counts_for_sample_set(
        genotype,
        valid_samples,
        encoded_allele_is_alt,
        minor_allele_encoded,
        master_n_samples,
        scratch,
    );
    let ac_alt = n_het + 2 * n_hom_alt;
    let ac_ref = n_het + 2 * n_hom_ref;
    ac_alt.min(ac_ref) as u32
}

#[cfg(test)]
mod encode_minor_tests;
#[cfg(test)]
mod scoped_complement_tests;
#[cfg(test)]
mod tests;
