use serde::{Deserialize, Serialize};

/// Policy for variants that cannot be aligned to the reference genome.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default, clap::ValueEnum,
)]
#[serde(rename_all = "kebab-case")]
pub enum ReferenceUnalignedVariants {
    /// Keep unaligned rows with PLINK A1=ALT labels and `info.reference_alignment`.
    #[default]
    Keep,
    /// Omit unaligned rows (legacy strict behavior).
    Drop,
}

impl ReferenceUnalignedVariants {
    pub fn as_metadata_str(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Drop => "drop",
        }
    }

    pub fn from_metadata_str(value: &str) -> Option<Self> {
        match value {
            "keep" => Some(Self::Keep),
            "drop" => Some(Self::Drop),
            _ => None,
        }
    }
}

/// Which BIM allele column carries the reference allele, when known.
///
/// PLINK BIM files do not record REF/ALT: the A1/A2 columns are minor/major by
/// convention, not reference-anchored. This declares the caller's knowledge so
/// convert can orient without guessing from column order:
///
/// - [`A1`](Self::A1) / [`A2`](Self::A2): the caller asserts that column is the
///   reference allele. A supplied FASTA validates the assertion; a conflict is
///   handled by the reference-unaligned policy.
/// - [`Unknown`](Self::Unknown): orientation is resolved by matching each allele
///   against the FASTA reference span at the variant's position (the only column
///   order that matches wins). This is the safe default: length alone cannot
///   decide REF/ALT for an indel, so a deletion (`CT -> C`) and an insertion
///   (`C -> CT`) at the same site are distinguished by the reference sequence,
///   not by which allele is shorter.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default, clap::ValueEnum,
)]
#[serde(rename_all = "kebab-case")]
pub enum BimRefAllele {
    /// The BIM A1 column is the reference allele.
    A1,
    /// The BIM A2 column is the reference allele.
    A2,
    /// Unknown; resolve orientation from the FASTA reference span.
    #[default]
    Unknown,
}

impl BimRefAllele {
    pub fn as_metadata_str(self) -> &'static str {
        match self {
            Self::A1 => "a1",
            Self::A2 => "a2",
            Self::Unknown => "unknown",
        }
    }

    pub fn from_metadata_str(value: &str) -> Option<Self> {
        match value {
            "a1" => Some(Self::A1),
            "a2" => Some(Self::A2),
            "unknown" => Some(Self::Unknown),
            _ => None,
        }
    }
}
