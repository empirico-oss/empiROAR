//! Sample-set membership for a variant-filter run.
//!
//! Include and exclude files select the output sample order. Ids stay in
//! source order.

use std::collections::HashSet;
use std::error::Error;

use super::VariantFilterRunner;
use empiroar_genotype_io::sample_selection::load_sample_id_set;

impl VariantFilterRunner {
    /// Load sample IDs from a file.
    ///
    /// FAM lines keep the IID (field 2). A one-field line keeps that token.
    /// Blank lines and lines whose first non-whitespace is `#` or `//` are
    /// skipped. An inline `#` is part of the token, not a comment.
    ///
    /// A remote sample file is read through the process's accepted storage
    /// policy; a local file never consults the owner.
    pub fn load_sample_ids_from_file(file_path: &str) -> Result<HashSet<String>, Box<dyn Error>> {
        load_sample_id_set(file_path)
    }

    /// Filter samples preserving relative order from source dataset
    pub fn filter_samples_preserving_order(
        source_sample_ids: &[String],
        include_set: Option<&HashSet<String>>,
        exclude_set: Option<&HashSet<String>>,
    ) -> Vec<String> {
        source_sample_ids
            .iter()
            .filter(|id| include_set.is_none_or(|s| s.contains(*id)))
            .filter(|id| exclude_set.is_none_or(|s| !s.contains(*id)))
            .cloned()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_filter_samples_preserving_order_include_only() {
        let source = vec![
            "sample_a".to_string(),
            "sample_b".to_string(),
            "sample_c".to_string(),
            "sample_d".to_string(),
            "sample_e".to_string(),
        ];

        let include: HashSet<String> = vec!["sample_c", "sample_a", "sample_e"]
            .into_iter()
            .map(|s| s.to_string())
            .collect();

        let result =
            VariantFilterRunner::filter_samples_preserving_order(&source, Some(&include), None);

        assert_eq!(result, vec!["sample_a", "sample_c", "sample_e"]);
    }

    #[test]
    fn test_filter_samples_preserving_order_exclude_only() {
        let source = vec![
            "sample_a".to_string(),
            "sample_b".to_string(),
            "sample_c".to_string(),
            "sample_d".to_string(),
            "sample_e".to_string(),
        ];

        let exclude: HashSet<String> = vec!["sample_b", "sample_d"]
            .into_iter()
            .map(|s| s.to_string())
            .collect();

        let result =
            VariantFilterRunner::filter_samples_preserving_order(&source, None, Some(&exclude));

        assert_eq!(result, vec!["sample_a", "sample_c", "sample_e"]);
    }

    #[test]
    fn test_filter_samples_preserving_order_include_then_exclude() {
        let source = vec![
            "sample_a".to_string(),
            "sample_b".to_string(),
            "sample_c".to_string(),
            "sample_d".to_string(),
            "sample_e".to_string(),
        ];

        let include: HashSet<String> = vec!["sample_a", "sample_b", "sample_c", "sample_d"]
            .into_iter()
            .map(|s| s.to_string())
            .collect();

        let exclude: HashSet<String> = vec!["sample_b"]
            .into_iter()
            .map(|s| s.to_string())
            .collect();

        let result = VariantFilterRunner::filter_samples_preserving_order(
            &source,
            Some(&include),
            Some(&exclude),
        );

        assert_eq!(result, vec!["sample_a", "sample_c", "sample_d"]);
    }

    #[test]
    fn test_filter_samples_no_filters() {
        let source = vec![
            "sample_a".to_string(),
            "sample_b".to_string(),
            "sample_c".to_string(),
        ];

        let result = VariantFilterRunner::filter_samples_preserving_order(&source, None, None);

        assert_eq!(result, source);
    }

    #[test]
    fn a_fam_include_file_keeps_iids_in_dataset_order() {
        let source = vec![
            "SAMPLE_A".to_string(),
            "SAMPLE_B".to_string(),
            "SAMPLE_C".to_string(),
        ];
        let mut file = tempfile::NamedTempFile::new().expect("temp fam");
        writeln!(
            file,
            "FAM001A SAMPLE_A 0 0 1 -9\nFAM001B SAMPLE_B 0 0 2 -9\n"
        )
        .expect("write fam");
        let include =
            VariantFilterRunner::load_sample_ids_from_file(file.path().to_str().expect("utf8"))
                .expect("read fam");
        let result =
            VariantFilterRunner::filter_samples_preserving_order(&source, Some(&include), None);
        assert_eq!(result, vec!["SAMPLE_A", "SAMPLE_B"]);
    }

    #[test]
    fn test_filter_samples_include_not_in_source() {
        let source = vec!["sample_a".to_string(), "sample_b".to_string()];

        let include: HashSet<String> = vec!["sample_a", "sample_x", "sample_y"]
            .into_iter()
            .map(|s| s.to_string())
            .collect();

        let result =
            VariantFilterRunner::filter_samples_preserving_order(&source, Some(&include), None);

        assert_eq!(result, vec!["sample_a"]);
    }
}
