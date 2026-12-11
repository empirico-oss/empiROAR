//! Error type, pair-restriction enum, and in-memory KING results.

use std::error::Error;
use std::fmt;

/// Largest `n` for which `--make-king` and an unfiltered table still allocate
/// the lower triangle. The stripe engine has no sample cap.
pub(crate) const KING_DENSE_MAX_SAMPLES: usize = 20_000;

use empiroar_core::king_counts::KingCounts;
use serde::{Deserialize, Serialize};

/// Errors produced by the KING-robust pipeline.
#[derive(Debug)]
pub enum KingError {
    /// Caller supplied an invalid configuration or input.
    InvalidInput(String),
    /// A numerical step failed.
    ComputationError(String),
    /// An I/O or storage operation failed.
    Io(String),
    /// Every variant was dropped by the selection filter, so there is nothing
    /// to compute.
    NoVariantsAfterFilter,
    /// Unfiltered all-pairs output would allocate the lower triangle, and `n`
    /// is above [`KING_DENSE_MAX_SAMPLES`].
    TriangleTooLarge { n: usize, cap: usize },
    /// Resident genotypes plus one stripe row do not fit in `--king-memory-mib`.
    ///
    /// `need_bytes` includes dense planes, sparse storage and the last pair-row (`(n - 1) * 20`).
    /// `dense_variants` is how many sites were packed into that matrix.
    MemoryBudgetTooSmall {
        n: usize,
        dense_variants: usize,
        need_bytes: usize,
        budget_bytes: usize,
    },
    /// Cutoff edges (`kinship > cutoff`, 8 bytes each) do not fit in the
    /// remainder of `--king-memory-mib` after resident genotypes and one
    /// pair-row. Raised before the edge list grows past that remainder.
    EdgeBudgetExceeded {
        n: usize,
        edges: usize,
        need_bytes: usize,
        budget_bytes: usize,
    },
}

impl fmt::Display for KingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KingError::InvalidInput(msg) => write!(f, "Invalid KING input: {msg}"),
            KingError::ComputationError(msg) => write!(f, "KING computation error: {msg}"),
            KingError::Io(msg) => write!(f, "KING I/O error: {msg}"),
            KingError::NoVariantsAfterFilter => write!(
                f,
                "No variants remain after selection filtering; nothing to compute"
            ),
            KingError::TriangleTooLarge { n, cap } => write!(
                f,
                "KING all-pairs output needs the lower triangle, which is refused above {cap} samples (got {n}). Pass --king-table-filter (for example 0.0442) or split the cohort with --sample-list. --make-king is not available above {cap} samples"
            ),
            KingError::MemoryBudgetTooSmall {
                n,
                dense_variants,
                need_bytes,
                budget_bytes,
            } => write!(
                f,
                "KING memory budget is {budget_bytes} bytes, below the {need_bytes} bytes needed for resident genotypes ({dense_variants} dense variants) plus one pair-row at {n} samples. Raise --king-memory-mib, LD-prune, or pass a variant subset"
            ),
            KingError::EdgeBudgetExceeded {
                n,
                edges,
                need_bytes,
                budget_bytes,
            } => write!(
                f,
                "KING cutoff retained {edges} edge(s) ({need_bytes} bytes at 8 bytes each) at {n} samples, above the {budget_bytes} bytes left in --king-memory-mib after resident genotypes and one pair-row. Raise --king-cutoff, raise --king-memory-mib, LD-prune, or pass a sample subset"
            ),
        }
    }
}

impl Error for KingError {}

/// Which KING parquet table to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KingOutputKind {
    /// Pairwise kinship table (`king/`).
    Table,
    /// Lower-triangle kinship matrix (`king_matrix/`).
    Matrix,
    /// Greedy unrelated-set membership (`king_cutoff/`).
    Cutoff,
}

impl fmt::Display for KingOutputKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            KingOutputKind::Table => "king",
            KingOutputKind::Matrix => "king_matrix",
            KingOutputKind::Cutoff => "king_cutoff",
        })
    }
}

/// Which sample pairs to retain after accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PairRestriction {
    /// Every lower-triangle pair.
    #[default]
    All,
    /// Pairs whose FID matches (text before the first space/tab, or the whole id).
    SameFamily,
    /// Pairs whose IID matches (text after the first space/tab, or the whole id).
    SameSample,
}

impl fmt::Display for PairRestriction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PairRestriction::All => "all",
            PairRestriction::SameFamily => "same-family",
            PairRestriction::SameSample => "same-sample",
        })
    }
}

/// One lower-triangle pair (`i > j`) with jointly-called genotype-class counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KingTableRow {
    /// Sample 2 (higher index).
    pub i: usize,
    /// Sample 1 (lower index).
    pub j: usize,
    pub counts: KingCounts,
}

/// In-memory KING-robust result over the analyzed sample subset.
#[derive(Debug, Clone)]
pub struct KingResult {
    pub sample_ids: Vec<String>,
    /// Lower-triangle pairs after [`PairRestriction`], in `(i, j)` order.
    pub rows: Vec<KingTableRow>,
    /// Number of variants streamed into the accumulator.
    pub n_variants_used: usize,
}

/// Split a sample id into `(fid, iid)`.
///
/// If `id` contains `_`, the split is on the first underscore; otherwise both
/// fields equal `id`.
pub(crate) fn split_fid_iid(id: &str) -> (&str, &str) {
    // Roar sample ids are IIDs; underscore is a legal character (e.g. ident_a).
    // Only a space or tab is treated as an FID/IID delimiter.
    match id.split_once([' ', '\t']) {
        Some((fid, iid)) if !fid.is_empty() && !iid.is_empty() => (fid, iid),
        _ => (id, id),
    }
}

/// Whether pair `(id_i, id_j)` survives [`PairRestriction`].
pub(crate) fn pair_passes_restriction(
    restriction: PairRestriction,
    id_i: &str,
    id_j: &str,
) -> bool {
    match restriction {
        PairRestriction::All => true,
        PairRestriction::SameFamily => split_fid_iid(id_i).0 == split_fid_iid(id_j).0,
        PairRestriction::SameSample => split_fid_iid(id_i).1 == split_fid_iid(id_j).1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_fid_iid_uses_space_or_tab_not_underscore() {
        assert_eq!(split_fid_iid("FAM1 ID1"), ("FAM1", "ID1"));
        assert_eq!(split_fid_iid("FAM1\tID1"), ("FAM1", "ID1"));
        assert_eq!(split_fid_iid("ident_a"), ("ident_a", "ident_a"));
        assert_eq!(split_fid_iid("S0000"), ("S0000", "S0000"));
    }

    #[test]
    fn pair_restriction_same_family_and_same_sample() {
        assert!(pair_passes_restriction(
            PairRestriction::All,
            "FAM1 A",
            "FAM2 B"
        ));
        assert!(pair_passes_restriction(
            PairRestriction::SameFamily,
            "FAM1 A",
            "FAM1 B"
        ));
        assert!(!pair_passes_restriction(
            PairRestriction::SameFamily,
            "FAM1 A",
            "FAM2 A"
        ));
        assert!(pair_passes_restriction(
            PairRestriction::SameSample,
            "FAM1 A",
            "FAM2 A"
        ));
        assert!(!pair_passes_restriction(
            PairRestriction::SameSample,
            "FAM1 A",
            "FAM1 B"
        ));
    }

    #[test]
    fn king_error_display_matches_house_style() {
        assert_eq!(
            KingError::InvalidInput("block_size must be >= 1".into()).to_string(),
            "Invalid KING input: block_size must be >= 1"
        );
        assert_eq!(
            KingError::NoVariantsAfterFilter.to_string(),
            "No variants remain after selection filtering; nothing to compute"
        );
        let edges = KingError::EdgeBudgetExceeded {
            n: 4,
            edges: 3,
            need_bytes: 24,
            budget_bytes: 16,
        };
        let msg = edges.to_string();
        assert!(msg.contains("--king-memory-mib"), "{msg}");
        assert!(msg.contains("3 edge"), "{msg}");
    }
}
