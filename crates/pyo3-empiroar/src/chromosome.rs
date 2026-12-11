//! Chromosome naming helpers for the Python readers.
//!
//! `empiroar_core::chromosome` owns the alias table and natural ordering; these
//! two wrappers let Python consult it instead of keeping a second copy that
//! could drift. Python-only input leniency (whitespace, zero-padded digits)
//! stays on the Python side, so these are exact pass-throughs.

use pyo3::prelude::*;

/// Canonical chromosome name for `chrom`, or `None` when it is unrecognised.
///
/// Args:
///     chrom: Chromosome spelling such as `"1"`, `"chr1"`, `"X"`, `"MT"` or
///         PLINK `"23"`. Matching is exact: no whitespace trimming and no
///         zero-padded digits.
///
/// Returns:
///     One of `chr1`..`chr22`, `chrX`, `chrY`, `chrM`, or `None`.
#[pyfunction]
pub fn canonical_chromosome(chrom: &str) -> Option<String> {
    empiroar_core::chromosome::canonical(chrom).map(std::borrow::Cow::into_owned)
}

/// Natural-order sort key for a chromosome spelling.
///
/// Args:
///     chrom: Chromosome spelling, with or without a `chr` prefix.
///
/// Returns:
///     1..22 for autosomes, 23 for X, 24 for Y, 25 for M, and 99 for anything
///     unrecognised so unknown names sort last.
#[pyfunction]
pub fn chromosome_sort_key(chrom: &str) -> u32 {
    empiroar_core::chromosome::sort_key(chrom)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_chromosome_collapses_aliases_and_rejects_unknowns() {
        assert_eq!(canonical_chromosome("chr1"), Some("chr1".to_string()));
        assert_eq!(canonical_chromosome("23"), Some("chrX".to_string()));
        assert_eq!(canonical_chromosome("MT"), Some("chrM".to_string()));
        assert_eq!(canonical_chromosome("01"), None);
        assert_eq!(canonical_chromosome(" 1"), None);
        assert_eq!(canonical_chromosome(""), None);
    }

    #[test]
    fn chromosome_sort_key_orders_naturally_with_unknown_last() {
        assert!(chromosome_sort_key("chr2") < chromosome_sort_key("chr10"));
        assert!(chromosome_sort_key("chr22") < chromosome_sort_key("chrX"));
        assert!(chromosome_sort_key("chrX") < chromosome_sort_key("chrY"));
        assert!(chromosome_sort_key("chrY") < chromosome_sort_key("chrM"));
        assert!(chromosome_sort_key("chrM") < chromosome_sort_key("scaffold"));
    }
}
