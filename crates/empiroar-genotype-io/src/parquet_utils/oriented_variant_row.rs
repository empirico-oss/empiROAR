//! Row-level variant bundle with a single orientation owner.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{OrientationMismatch, VariantOrientation};

use super::genotype_source::VariantMetadata;
use super::variant_info::RoarVariantInfo;

/// One variant row: allele labels, a single orientation value, and roaring bitmaps.
///
/// Orientation is owned here and mirrored onto [`ETXRoaringGenotype`] so GWAS
/// block decode can still use genotype-only vectors without metadata.
#[derive(Debug, Clone)]
pub struct OrientedVariantRow {
    metadata: VariantMetadata,
    orientation: VariantOrientation,
    genotype: ETXRoaringGenotype,
}

impl OrientedVariantRow {
    /// Build a row when orientation is authoritative and the genotype may carry
    /// default or stale flags. Applies `orientation` onto `genotype`.
    pub fn new(
        metadata: VariantMetadata,
        orientation: VariantOrientation,
        mut genotype: ETXRoaringGenotype,
    ) -> Self {
        orientation.apply_to_genotype(&mut genotype);
        Self {
            metadata,
            orientation,
            genotype,
        }
    }

    /// Reject when `genotype` orientation flags already disagree with `orientation`.
    pub fn try_new(
        metadata: VariantMetadata,
        orientation: VariantOrientation,
        genotype: ETXRoaringGenotype,
    ) -> Result<Self, OrientationMismatch> {
        if !orientation.matches_genotype(&genotype) {
            return Err(OrientationMismatch::between(
                metadata.id.clone(),
                orientation,
                &genotype,
            ));
        }
        Ok(Self {
            metadata,
            orientation,
            genotype,
        })
    }

    /// Provisional PLINK labels with default orientation and empty bitmaps.
    pub fn provisional_plink(
        chrom: String,
        pos: u32,
        id: String,
        a1: String,
        a2: String,
        genotype: ETXRoaringGenotype,
    ) -> Self {
        Self::new(
            VariantMetadata::provisional_plink(chrom, pos, id, a1, a2),
            VariantOrientation::PROVISIONAL_PLINK,
            genotype,
        )
    }

    pub fn metadata(&self) -> &VariantMetadata {
        &self.metadata
    }

    pub fn metadata_mut(&mut self) -> &mut VariantMetadata {
        &mut self.metadata
    }

    pub fn orientation(&self) -> VariantOrientation {
        self.orientation
    }

    pub fn set_orientation(&mut self, orientation: VariantOrientation) {
        self.orientation = orientation;
        orientation.apply_to_genotype(&mut self.genotype);
    }

    pub fn genotype(&self) -> &ETXRoaringGenotype {
        &self.genotype
    }

    pub fn genotype_mut(&mut self) -> &mut ETXRoaringGenotype {
        &mut self.genotype
    }

    pub fn ensure_consistent(&self) -> Result<(), OrientationMismatch> {
        if self.orientation.matches_genotype(&self.genotype) {
            Ok(())
        } else {
            Err(OrientationMismatch::between(
                self.metadata.id.clone(),
                self.orientation,
                &self.genotype,
            ))
        }
    }

    pub fn into_parts(self) -> (VariantMetadata, VariantOrientation, ETXRoaringGenotype) {
        (self.metadata, self.orientation, self.genotype)
    }

    pub fn replace_genotype(
        mut self,
        mut genotype: ETXRoaringGenotype,
    ) -> Result<Self, OrientationMismatch> {
        if !self.orientation.matches_genotype(&genotype) {
            return Err(OrientationMismatch::between(
                self.metadata.id.clone(),
                self.orientation,
                &genotype,
            ));
        }
        genotype.variant_id.clone_from(&self.metadata.id);
        self.genotype = genotype;
        Ok(self)
    }

    pub fn with_info(mut self, info: RoarVariantInfo) -> Self {
        self.metadata.info = info;
        self
    }
}
