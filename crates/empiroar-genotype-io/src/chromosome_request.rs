//! Check a user's chromosome request against the partitions a dataset holds.

use empiroar_core::chromosome::selection::ChromosomeSelection;

/// Canonicalize `requested` and require every named chromosome to be a
/// partition of the dataset.
///
/// `flag` prefixes the error so the message names the option the user typed.
/// An empty request means every chromosome and is returned empty without a
/// dataset check.
pub fn resolve_chromosome_request(
    flag: &str,
    requested: &[String],
    dataset_chromosomes: &[String],
) -> Result<Vec<String>, String> {
    ChromosomeSelection::parse(requested.iter().map(String::as_str))
        .map_err(|err| format!("{flag}: {err}"))?
        .resolve(dataset_chromosomes)
        .map(ChromosomeSelection::into_vec)
        .map_err(|err| format!("{flag}: {err}"))
}

#[cfg(test)]
mod tests {
    use super::resolve_chromosome_request;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    #[test]
    fn empty_request_means_all_chromosomes() {
        let resolved = resolve_chromosome_request("--chromosomes", &[], &strings(&["chr1"]));
        assert_eq!(resolved, Ok(Vec::new()));
    }

    #[test]
    fn bare_token_resolves_to_the_canonical_partition() {
        let resolved =
            resolve_chromosome_request("--chromosomes", &strings(&["2"]), &strings(&["chr2"]));
        assert_eq!(resolved, Ok(strings(&["chr2"])));
    }

    #[test]
    fn absent_chromosome_names_the_flag_and_the_dataset() {
        let err = resolve_chromosome_request(
            "--target-chromosomes",
            &strings(&["chr9"]),
            &strings(&["chr2", "chr1"]),
        )
        .unwrap_err();
        assert_eq!(
            err,
            "--target-chromosomes: 'chr9' is not in the dataset. \
             Dataset chromosomes: chr1, chr2."
        );
    }

    #[test]
    fn legacy_alias_partition_is_rejected() {
        let err =
            resolve_chromosome_request("--chromosomes", &strings(&["chr1"]), &strings(&["1"]))
                .unwrap_err();
        assert!(
            err.starts_with("--chromosomes: Dataset chromosome partitions are not canonical: 1."),
            "unexpected message: {err}"
        );
    }

    #[test]
    fn unknown_token_names_the_flag() {
        let err = resolve_chromosome_request("--chromosomes", &strings(&["foo"]), &[]).unwrap_err();
        assert!(err.starts_with("--chromosomes: ") && err.contains("'foo'"));
    }
}
