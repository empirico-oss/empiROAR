//! A user's chromosome request, canonicalized and checked against a dataset.
//!
//! `parse` turns CLI tokens into canonical names. `resolve` checks those names
//! against the partition values a dataset actually holds. Callers name the
//! flag they came from when they report an error.

use super::{canonical, canonicalize_requested, validate_canonical, UnknownChromosomeToken};

/// Canonical chromosomes a request names, in first-seen order. Empty means
/// every chromosome in the dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChromosomeSelection(Vec<String>);

/// Why a chromosome request cannot be matched to a dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChromosomeSelectionError {
    /// A request token is not a recognised chromosome spelling.
    Unknown(UnknownChromosomeToken),
    /// The canonical chromosome has no partition in the dataset.
    ///
    /// `dataset` holds the distinct partition values in natural chromosome order.
    Absent {
        chromosome: String,
        dataset: Vec<String>,
    },
    /// An alias spelling of a requested chromosome is present in the dataset.
    /// `dataset` holds only the distinct alias values, in natural order.
    ///
    /// Also returned by [`require_canonical_partitions`] for any partition value
    /// that is not canonical, with `dataset` holding the distinct offending values.
    NonCanonical { dataset: Vec<String> },
}

impl ChromosomeSelection {
    /// Canonicalize request tokens. Blank tokens are dropped and repeats collapse.
    pub fn parse<'a>(
        tokens: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self, UnknownChromosomeToken> {
        canonicalize_requested(tokens).map(Self)
    }

    /// True when the request names no chromosome, meaning every chromosome.
    pub fn is_all(&self) -> bool {
        self.0.is_empty()
    }

    /// Canonical names in request order. Empty when [`is_all`](Self::is_all).
    pub fn as_slice(&self) -> &[String] {
        &self.0
    }

    /// Check every named chromosome against `dataset` partition values.
    ///
    /// Each named chromosome must occur verbatim. An alias spelling of it in the
    /// dataset is rejected: a per-chromosome subtraction keyed by exact label
    /// would otherwise miss those partitions. An all-chromosome request is
    /// accepted without a dataset check.
    pub fn resolve(self, dataset: &[String]) -> Result<Self, ChromosomeSelectionError> {
        for name in &self.0 {
            let aliases = distinct_where(dataset, |value| {
                value != name && canonical(value).as_deref() == Some(name.as_str())
            });
            if !aliases.is_empty() {
                return Err(ChromosomeSelectionError::NonCanonical { dataset: aliases });
            }
            if !dataset.contains(name) {
                return Err(ChromosomeSelectionError::Absent {
                    chromosome: name.clone(),
                    dataset: distinct_where(dataset, |_| true),
                });
            }
        }
        Ok(self)
    }

    /// Canonical names in request order, consuming the selection.
    pub fn into_vec(self) -> Vec<String> {
        self.0
    }
}

/// Accept `dataset` only when every partition value is already canonical.
pub fn require_canonical_partitions(dataset: &[String]) -> Result<(), ChromosomeSelectionError> {
    let offending = distinct_where(dataset, |value| validate_canonical(value).is_err());
    if offending.is_empty() {
        Ok(())
    } else {
        Err(ChromosomeSelectionError::NonCanonical { dataset: offending })
    }
}

impl From<UnknownChromosomeToken> for ChromosomeSelectionError {
    fn from(err: UnknownChromosomeToken) -> Self {
        Self::Unknown(err)
    }
}

impl std::fmt::Display for ChromosomeSelectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unknown(err) => write!(f, "{err}"),
            Self::Absent {
                chromosome,
                dataset,
            } => write!(
                f,
                "'{chromosome}' is not in the dataset. Dataset chromosomes: {}.",
                chromosome_list(dataset)
            ),
            Self::NonCanonical { dataset } => write!(
                f,
                "Dataset chromosome partitions are not canonical: {}. Re-convert the dataset so partitions use canonical names (for example, 'chr1').",
                chromosome_list(dataset)
            ),
        }
    }
}

impl std::error::Error for ChromosomeSelectionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Unknown(err) => Some(err),
            Self::Absent { .. } | Self::NonCanonical { .. } => None,
        }
    }
}

/// Distinct values that pass `keep`, in natural chromosome order.
fn distinct_where(chromosomes: &[String], keep: impl Fn(&str) -> bool) -> Vec<String> {
    let mut distinct: Vec<String> = Vec::new();
    for chromosome in chromosomes {
        if keep(chromosome.as_str()) && !distinct.contains(chromosome) {
            distinct.push(chromosome.clone());
        }
    }
    distinct.sort_by(|left, right| super::compare(left, right));
    distinct
}

fn chromosome_list(chromosomes: &[String]) -> String {
    if chromosomes.is_empty() {
        "(none)".to_string()
    } else {
        chromosomes.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::{require_canonical_partitions, ChromosomeSelection, ChromosomeSelectionError};

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    fn parsed(tokens: &[&str]) -> ChromosomeSelection {
        ChromosomeSelection::parse(tokens.iter().copied()).unwrap()
    }

    #[test]
    fn parse_canonicalizes_every_accepted_spelling() {
        assert_eq!(
            parsed(&["21", "X", "23", "XY", "25", "MT", "chr22"]).as_slice(),
            strings(&["chr21", "chrX", "chrM", "chr22"]).as_slice()
        );
    }

    #[test]
    fn parse_drops_blank_tokens_and_collapses_repeats() {
        assert_eq!(
            parsed(&["chr1", "", " 1 ", "chr2"]).as_slice(),
            strings(&["chr1", "chr2"]).as_slice()
        );
    }

    #[test]
    fn parse_of_only_blank_tokens_is_all_chromosomes() {
        assert!(parsed(&["", "  "]).is_all());
        assert!(ChromosomeSelection::parse([] as [&str; 0])
            .unwrap()
            .is_all());
    }

    #[test]
    fn parse_rejects_an_unrecognised_token() {
        let err = ChromosomeSelection::parse(["chr1", "chrUn"]).unwrap_err();
        assert!(err.to_string().contains("'chrUn'"));
    }

    #[test]
    fn resolve_accepts_a_request_present_in_the_dataset() {
        let resolved = parsed(&["21"])
            .resolve(&strings(&["chr21", "chr1"]))
            .unwrap();
        assert_eq!(resolved.as_slice(), strings(&["chr21"]).as_slice());
    }

    #[test]
    fn resolve_of_all_chromosomes_skips_the_dataset_check() {
        let resolved = parsed(&[]).resolve(&strings(&["1", "chr2"])).unwrap();
        assert!(resolved.is_all());
    }

    #[test]
    fn resolve_names_an_absent_chromosome_and_the_dataset_in_natural_order() {
        let err = parsed(&["chrY"])
            .resolve(&strings(&["chr2", "chr1", "chr1"]))
            .unwrap_err();
        assert_eq!(
            err,
            ChromosomeSelectionError::Absent {
                chromosome: "chrY".to_string(),
                dataset: strings(&["chr1", "chr2"]),
            }
        );
        assert_eq!(
            err.to_string(),
            "'chrY' is not in the dataset. Dataset chromosomes: chr1, chr2."
        );
    }

    #[test]
    fn resolve_lists_none_for_an_empty_dataset() {
        let err = parsed(&["chr1"]).resolve(&[]).unwrap_err();
        assert_eq!(
            err.to_string(),
            "'chr1' is not in the dataset. Dataset chromosomes: (none)."
        );
    }

    #[test]
    fn resolve_rejects_an_alias_of_a_requested_chromosome_in_the_dataset() {
        let err = parsed(&["chr1"])
            .resolve(&strings(&["1", "chr1", "chr2"]))
            .unwrap_err();
        assert_eq!(
            err,
            ChromosomeSelectionError::NonCanonical {
                dataset: strings(&["1"]),
            }
        );
    }

    #[test]
    fn resolve_ignores_unrelated_legacy_partitions() {
        let resolved = parsed(&["chr1"]).resolve(&strings(&["chr1", "2"])).unwrap();
        assert_eq!(resolved.as_slice(), strings(&["chr1"]).as_slice());
    }

    #[test]
    fn resolve_collapses_a_duplicated_alias_in_the_dataset() {
        let err = parsed(&["chr1"])
            .resolve(&strings(&["1", "1", "chr1"]))
            .unwrap_err();
        assert_eq!(
            err,
            ChromosomeSelectionError::NonCanonical {
                dataset: strings(&["1"]),
            }
        );
    }

    #[test]
    fn resolve_rejects_non_one_aliases_of_a_requested_chromosome() {
        let err = parsed(&["X"]).resolve(&strings(&["23", "XY"])).unwrap_err();
        assert_eq!(
            err,
            ChromosomeSelectionError::NonCanonical {
                dataset: strings(&["23", "XY"]),
            }
        );
    }

    #[test]
    fn resolve_reports_a_later_absent_name_after_an_earlier_present_one() {
        let err = parsed(&["chr1", "chr2"])
            .resolve(&strings(&["chr1"]))
            .unwrap_err();
        assert!(matches!(
            err,
            ChromosomeSelectionError::Absent { ref chromosome, .. } if chromosome == "chr2"
        ));
    }

    #[test]
    fn parse_is_case_sensitive() {
        assert!(ChromosomeSelection::parse(["x"]).is_err());
        assert!(ChromosomeSelection::parse(["CHR1"]).is_err());
    }

    #[test]
    fn require_canonical_partitions_reports_an_unknown_value_and_duplicates_once() {
        let err = require_canonical_partitions(&strings(&["chrUn", "1", "1"])).unwrap_err();
        assert_eq!(
            err,
            ChromosomeSelectionError::NonCanonical {
                dataset: strings(&["1", "chrUn"]),
            }
        );
    }

    #[test]
    fn require_canonical_partitions_lists_only_offending_values() {
        assert!(require_canonical_partitions(&strings(&["chr1", "chrX"])).is_ok());
        let err = require_canonical_partitions(&strings(&["2", "chr1", "1"])).unwrap_err();
        assert_eq!(
            err,
            ChromosomeSelectionError::NonCanonical {
                dataset: strings(&["1", "2"]),
            }
        );
    }
}
