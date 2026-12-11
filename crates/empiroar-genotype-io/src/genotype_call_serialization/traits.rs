use empiroar_core::genetic_utils::ETXRoaringGenotype;

use super::GenotypeClassOverlap;

/// Trait for serializing and deserializing genotype data
pub trait GenotypeSerializer: Send + Sync {
    /// Serialize a genotype into bytes, refusing one whose classes overlap.
    fn serialize(&self, genotype: &ETXRoaringGenotype) -> Result<Vec<u8>, GenotypeClassOverlap>;

    /// Deserialize bytes into a genotype
    /// Returns None if deserialization fails
    fn deserialize(&self, data: &[u8], variant_id: &str) -> Option<ETXRoaringGenotype>;
}
