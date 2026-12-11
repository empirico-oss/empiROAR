//! Typed discriminator for the kind of genetic entity a row identifies.
//!
//! A roar row's identity is not always a biological variant: gene-burden
//! aggregates, multi-variant genotype composites, and (reserved for the future)
//! haplotypes, region burdens, structural variants, and polygenic scores share
//! the same storage but carry different semantics for position and allele logic.
//!
//! The type is a dataset-wide constant stamped once into `metadata.json`, not a
//! per-row column. It persists as its `snake_case` variant name so the metadata
//! file stays human-readable and self-describing.
//!
//! Deserialization is fail-loud: an unknown token is rejected by serde rather
//! than silently coerced to [`GeneticEntityType::Variant`]. Coercing a
//! forward-written entity type into a SNP and feeding it to position/allele
//! logic is precisely the misinterpretation this type exists to prevent.

/// The kind of genetic entity a row identifies.
///
/// Persisted as its `snake_case` variant name in `metadata.json`
/// (`"variant"`, `"gene_burden"`, `"composite"`). A `metadata.json` written
/// before this field existed deserializes to the [`Default`] (`Variant`) via
/// `#[serde(default)]` at the container. Reserved future variants: `Haplotype`,
/// `RegionBurden`, `StructuralVariant`, `PolygenicScore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeneticEntityType {
    /// A biological variant identified by `chrom:pos:ref:alt` (or an opaque
    /// label such as an RSID). The only positional entity.
    #[default]
    Variant,
    /// A gene-burden aggregate. Has no single genomic position and no
    /// biological ref/alt alleles.
    GeneBurden,
    /// A synthetic entity defined by a combination of genotypes at several
    /// variants (ids such as `combo:{name}`). Has no single genomic position
    /// and no biological ref/alt alleles.
    Composite,
}

impl GeneticEntityType {
    /// Whether this entity has a single genomic position that position-based
    /// logic (LD windowing, prune, clump) may use. True only for
    /// [`GeneticEntityType::Variant`].
    #[inline]
    pub fn is_positional(self) -> bool {
        // Exhaustive so a new variant forces an explicit positional decision.
        match self {
            Self::Variant => true,
            Self::GeneBurden | Self::Composite => false,
        }
    }

    /// Whether this entity has biological ref/alt alleles that allele-based
    /// export (PLINK, VCF) may emit. True only for
    /// [`GeneticEntityType::Variant`]; burden aggregates and composites carry
    /// placeholder alleles that must not be written as real alleles.
    #[inline]
    pub fn requires_biological_alleles(self) -> bool {
        // Exhaustive so a new variant forces an explicit allele-semantics decision.
        match self {
            Self::Variant => true,
            Self::GeneBurden | Self::Composite => false,
        }
    }
}

impl std::fmt::Display for GeneticEntityType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::Variant => "Variant",
            Self::GeneBurden => "GeneBurden",
            Self::Composite => "Composite",
        };
        f.write_str(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [GeneticEntityType; 3] = [
        GeneticEntityType::Variant,
        GeneticEntityType::GeneBurden,
        GeneticEntityType::Composite,
    ];

    #[test]
    fn default_is_variant() {
        assert_eq!(GeneticEntityType::default(), GeneticEntityType::Variant);
    }

    #[test]
    fn is_positional_truth_table() {
        assert!(GeneticEntityType::Variant.is_positional());
        assert!(!GeneticEntityType::GeneBurden.is_positional());
        assert!(!GeneticEntityType::Composite.is_positional());
    }

    #[test]
    fn requires_biological_alleles_truth_table() {
        assert!(GeneticEntityType::Variant.requires_biological_alleles());
        assert!(!GeneticEntityType::GeneBurden.requires_biological_alleles());
        assert!(!GeneticEntityType::Composite.requires_biological_alleles());
    }

    #[test]
    fn serializes_as_snake_case_name() {
        assert_eq!(
            serde_json::to_string(&GeneticEntityType::GeneBurden).unwrap(),
            "\"gene_burden\""
        );
        assert_eq!(
            serde_json::to_string(&GeneticEntityType::Variant).unwrap(),
            "\"variant\""
        );
        assert_eq!(
            serde_json::to_string(&GeneticEntityType::Composite).unwrap(),
            "\"composite\""
        );
    }

    #[test]
    fn deserializes_from_name() {
        for entity in ALL {
            let json = serde_json::to_string(&entity).unwrap();
            let back: GeneticEntityType = serde_json::from_str(&json).unwrap();
            assert_eq!(back, entity);
        }
    }

    #[test]
    fn deserialize_rejects_unknown_name() {
        assert!(serde_json::from_str::<GeneticEntityType>("\"haplotype\"").is_err());
    }

    #[test]
    fn display_is_variant_name() {
        assert_eq!(GeneticEntityType::Variant.to_string(), "Variant");
        assert_eq!(GeneticEntityType::GeneBurden.to_string(), "GeneBurden");
        assert_eq!(GeneticEntityType::Composite.to_string(), "Composite");
    }
}
