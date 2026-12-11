use croaring::Bitmap;

use crate::genotype_orientation::VariantOrientation;

#[derive(Debug)]
pub struct ETXRoaringGenotype {
    pub variant_id: String,
    pub hets: Bitmap,
    /// Homozygotes of the encoded allele. That is parquet ALT/ALT when
    /// `encoded_allele_is_alt && !encoded_allele_flip`, including an unflipped
    /// minor-encoded row whose minor allele is the `alt` label. It is REF/REF
    /// when `encoded_allele_flip` or when reference alignment swapped the labels.
    /// Recover ALT/ALT with `DatasetGenotypeCoding::alt_coded_for_analysis`.
    pub encoded_homs: Bitmap,
    pub missings: Bitmap,
    /// Parquet ALT orientation; `false` when reference alignment swapped labels.
    encoded_allele_is_alt: bool,
    /// Tier-A convert-time hom-complement audit (`minor_allele_encoded` datasets).
    encoded_allele_flip: bool,
}

impl Clone for ETXRoaringGenotype {
    fn clone(&self) -> Self {
        ETXRoaringGenotype {
            variant_id: self.variant_id.clone(),
            hets: self.hets.clone(),
            encoded_homs: self.encoded_homs.clone(),
            missings: self.missings.clone(),
            encoded_allele_is_alt: self.encoded_allele_is_alt,
            encoded_allele_flip: self.encoded_allele_flip,
        }
    }
}

impl ETXRoaringGenotype {
    pub fn new(variant_id: String) -> Self {
        ETXRoaringGenotype {
            variant_id,
            hets: Bitmap::new(),
            encoded_homs: Bitmap::new(),
            missings: Bitmap::new(),
            encoded_allele_is_alt: true,
            encoded_allele_flip: false,
        }
    }

    /// Build a genotype with explicit bitmaps and orientation (tests and harnesses).
    pub fn from_bitmaps(
        variant_id: String,
        hets: Bitmap,
        encoded_homs: Bitmap,
        missings: Bitmap,
        orientation: VariantOrientation,
    ) -> Self {
        let mut genotype = Self::new(variant_id);
        genotype.hets = hets;
        genotype.encoded_homs = encoded_homs;
        genotype.missings = missings;
        orientation.apply_to_genotype(&mut genotype);
        genotype
    }

    #[inline]
    pub fn orientation(&self) -> VariantOrientation {
        VariantOrientation::from_parquet_columns(
            self.encoded_allele_is_alt,
            self.encoded_allele_flip,
        )
    }

    #[inline]
    pub fn set_orientation(&mut self, orientation: VariantOrientation) {
        orientation.apply_to_genotype(self);
    }

    #[inline]
    pub fn encoded_allele_is_alt(&self) -> bool {
        self.encoded_allele_is_alt
    }

    #[inline]
    pub fn encoded_allele_flip(&self) -> bool {
        self.encoded_allele_flip
    }

    #[inline]
    pub fn set_encoded_allele_is_alt(&mut self, value: bool) {
        self.encoded_allele_is_alt = value;
    }

    #[inline]
    pub fn set_encoded_allele_flip(&mut self, value: bool) {
        self.encoded_allele_flip = value;
    }

    #[inline]
    pub(crate) fn set_orientation_fields(
        &mut self,
        encoded_allele_is_alt: bool,
        encoded_allele_flip: bool,
    ) {
        self.encoded_allele_is_alt = encoded_allele_is_alt;
        self.encoded_allele_flip = encoded_allele_flip;
    }

    pub fn from_oriented_owned(
        oriented: crate::genotype_orientation::OrientedGenotypeOwned,
    ) -> Self {
        oriented.genotype
    }

    pub fn as_oriented(&self) -> crate::genotype_orientation::OrientedGenotype<'_> {
        crate::genotype_orientation::OrientedGenotype::from_storage(self)
    }
}
