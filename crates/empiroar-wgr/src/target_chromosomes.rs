//! Resolve requested WGR target chromosomes against dataset partition values.

use empiroar_core::chromosome::selection::{
    require_canonical_partitions, ChromosomeSelection, ChromosomeSelectionError,
};

/// Canonical chromosomes requested for a WGR run.
///
/// An empty list means every chromosome in the dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TargetChromosomes(ChromosomeSelection);

impl TargetChromosomes {
    /// Canonicalize `requested` and check it against `dataset_chromosomes`.
    ///
    /// An all-chromosome request is accepted only when every dataset partition
    /// is canonical, so a legacy `chrom=1` partition fails here rather than at
    /// the write boundary. A named request follows [`ChromosomeSelection::resolve`].
    /// WGR also needs that check because LOCO subtracts blocks keyed by the exact
    /// chromosome label, so an alias partition would leak into the prediction.
    pub(crate) fn resolve(
        requested: &[String],
        dataset_chromosomes: &[String],
    ) -> Result<Self, ChromosomeSelectionError> {
        let selection = ChromosomeSelection::parse(requested.iter().map(String::as_str))?;
        let selection = if selection.is_all() {
            require_canonical_partitions(dataset_chromosomes)?;
            selection
        } else {
            selection.resolve(dataset_chromosomes)?
        };
        Ok(Self(selection))
    }

    /// Canonical requested chromosomes. Empty means all chromosomes.
    pub(crate) fn as_slice(&self) -> &[String] {
        self.0.as_slice()
    }

    /// Chromosomes named in the skip manifest: the request, or, when the
    /// request is empty, `dataset_chromosomes` in the order given.
    ///
    /// `dataset_chromosomes` must already be distinct. Callers pass the
    /// first-seen partition list (empty names omitted) from the genotype
    /// repository.
    pub(crate) fn emitted(&self, dataset_chromosomes: &[String]) -> Vec<String> {
        if self.0.is_all() {
            dataset_chromosomes.to_vec()
        } else {
            self.0.as_slice().to_vec()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TargetChromosomes;
    use empiroar_core::chromosome::selection::ChromosomeSelectionError;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    #[test]
    fn mixed_spellings_of_a_requested_chromosome_are_non_canonical() {
        let dataset = strings(&["1", "chr1", "chr2"]);
        let err = TargetChromosomes::resolve(&strings(&["chr1"]), &dataset).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Dataset chromosome partitions are not canonical: 1. Re-convert the dataset so partitions use canonical names (for example, 'chr1')."
        );
    }

    #[test]
    fn empty_request_rejects_a_legacy_dataset() {
        let dataset = strings(&["1", "chr2"]);
        let err = TargetChromosomes::resolve(&[], &dataset).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Dataset chromosome partitions are not canonical: 1. Re-convert the dataset so partitions use canonical names (for example, 'chr1')."
        );

        let both = strings(&["2", "1"]);
        let err = TargetChromosomes::resolve(&[], &both).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Dataset chromosome partitions are not canonical: 1, 2. Re-convert the dataset so partitions use canonical names (for example, 'chr1')."
        );
    }

    #[test]
    fn non_empty_request_ignores_unrelated_legacy_partitions() {
        let dataset = strings(&["chr1", "2"]);
        let resolved = TargetChromosomes::resolve(&strings(&["chr1"]), &dataset).unwrap();
        assert_eq!(resolved.as_slice(), strings(&["chr1"]).as_slice());
    }

    #[test]
    fn bare_token_resolves_against_canonical_dataset() {
        let dataset = strings(&["chr1", "chr2"]);
        let resolved = TargetChromosomes::resolve(&strings(&["1"]), &dataset).unwrap();
        assert_eq!(resolved.as_slice(), strings(&["chr1"]).as_slice());
        assert_eq!(resolved.emitted(&dataset), strings(&["chr1"]));
    }

    #[test]
    fn empty_request_means_all_chromosomes() {
        let dataset = strings(&["chr2", "chr1"]);
        let resolved = TargetChromosomes::resolve(&[], &dataset).unwrap();
        assert!(resolved.as_slice().is_empty());
        assert_eq!(resolved.emitted(&dataset), strings(&["chr2", "chr1"]));

        let blank = TargetChromosomes::resolve(&strings(&["", "  "]), &dataset).unwrap();
        assert!(blank.as_slice().is_empty());
    }

    #[test]
    fn duplicate_request_tokens_collapse() {
        let dataset = strings(&["chr1", "chr2"]);
        let resolved = TargetChromosomes::resolve(&strings(&["1", "chr1"]), &dataset).unwrap();
        assert_eq!(resolved.as_slice(), strings(&["chr1"]).as_slice());
    }

    #[test]
    fn request_order_is_preserved_for_mixed_spellings() {
        let dataset = strings(&["chr1", "chr2"]);
        let resolved = TargetChromosomes::resolve(&strings(&["2", "chr1"]), &dataset).unwrap();
        let expected = strings(&["chr2", "chr1"]);
        assert_eq!(resolved.as_slice(), expected.as_slice());
        assert_eq!(resolved.emitted(&dataset), expected);
    }

    #[test]
    fn first_absent_request_wins_over_a_later_alias() {
        let dataset = strings(&["1", "chr1"]);
        let err = TargetChromosomes::resolve(&strings(&["chrY", "chr1"]), &dataset).unwrap_err();
        assert!(matches!(
            err,
            ChromosomeSelectionError::Absent { ref chromosome, .. } if chromosome == "chrY"
        ));
        assert_eq!(
            err.to_string(),
            "'chrY' is not in the dataset. Dataset chromosomes: 1, chr1."
        );
    }

    #[test]
    fn absent_chromosome_lists_dataset_in_natural_order() {
        let dataset = strings(&["chr2", "chr1", "chr1"]);
        let err = TargetChromosomes::resolve(&strings(&["chrY"]), &dataset).unwrap_err();
        assert!(matches!(err, ChromosomeSelectionError::Absent { .. }));
        assert_eq!(
            err.to_string(),
            "'chrY' is not in the dataset. Dataset chromosomes: chr1, chr2."
        );
    }

    #[test]
    fn legacy_dataset_spelling_is_non_canonical() {
        let dataset = strings(&["2", "1"]);
        let err = TargetChromosomes::resolve(&strings(&["chr1"]), &dataset).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Dataset chromosome partitions are not canonical: 1. Re-convert the dataset so partitions use canonical names (for example, 'chr1')."
        );
    }

    #[test]
    fn legacy_dataset_without_a_matching_chromosome_is_absent() {
        let dataset = strings(&["1", "2"]);
        let err = TargetChromosomes::resolve(&strings(&["chrY"]), &dataset).unwrap_err();
        assert!(matches!(err, ChromosomeSelectionError::Absent { .. }));
        assert_eq!(
            err.to_string(),
            "'chrY' is not in the dataset. Dataset chromosomes: 1, 2."
        );
    }

    #[test]
    fn unknown_token_is_rejected() {
        let err = TargetChromosomes::resolve(&strings(&["foo"]), &strings(&["chr1"])).unwrap_err();
        assert!(matches!(err, ChromosomeSelectionError::Unknown(_)));
        assert!(err.to_string().contains("'foo'"));
        let _boxed: Box<dyn std::error::Error> = Box::new(err);
    }

    #[test]
    fn absent_on_an_empty_dataset_lists_none() {
        let err = TargetChromosomes::resolve(&strings(&["chr1"]), &[]).unwrap_err();
        assert_eq!(
            err.to_string(),
            "'chr1' is not in the dataset. Dataset chromosomes: (none)."
        );
    }
}
