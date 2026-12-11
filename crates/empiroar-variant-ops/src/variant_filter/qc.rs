//! QC sample-set membership for variant-filter counts.
//!
//! An excluded id is dropped. An include-list omission is not: the id is
//! still in the source master, so it still has a count.

use std::collections::HashSet;
use std::error::Error;

use log::info;

use super::VariantFilterRunner;

impl VariantFilterRunner {
    pub(super) fn resolve_qc_sample_set(
        &self,
        source_sample_ids: &[String],
        _filtered_sample_ids: &[String],
        excluded_ids: &HashSet<String>,
    ) -> Result<Option<Vec<String>>, Box<dyn Error>> {
        let Some(ref file_path) = self.config.qc_samples_file else {
            return Ok(None);
        };
        // File order, not HashSet order: the first absent id is the miss.
        // `load_sample_ids_from_file` returns a set, so it cannot name that id.
        let qc_ids = empiroar_identity::sample_set_config::read_sample_ids_from_file(file_path)?;
        let qc_set: HashSet<&str> = qc_ids.iter().map(String::as_str).collect();
        // Exclude drops the id. An include-list omission does not: the id is
        // still in the source master, so it still has a count.
        let valid_qc_ids: Vec<String> = source_sample_ids
            .iter()
            .filter(|id| qc_set.contains(id.as_str()) && !excluded_ids.contains(*id))
            .cloned()
            .collect();
        if valid_qc_ids.is_empty() {
            let source: HashSet<&str> = source_sample_ids.iter().map(String::as_str).collect();
            let dataset = source_sample_ids
                .first()
                .map(String::as_str)
                .unwrap_or("(none)");
            if let Some(missing) = qc_ids.iter().find(|id| !source.contains(id.as_str())) {
                let excluded = if excluded_ids.is_empty() {
                    String::new()
                } else {
                    " after --exclude-samples".to_string()
                };
                return Err(format!(
                    "No QC samples remain. --qc-samples '{file_path}' requested '{missing}' but the dataset sample ids include '{dataset}'{excluded}. An include-list omission does not drop a QC id."
                )
                .into());
            }
            return Err(format!(
                "No QC samples remain. --exclude-samples removed the remaining QC cohort. --qc-samples '{file_path}' named only ids present in the dataset, which include '{dataset}'. An include-list omission does not drop a QC id."
            )
            .into());
        }
        info!(
            "Using {} samples for QC calculations (from --qc-samples)",
            valid_qc_ids.len()
        );
        Ok(Some(valid_qc_ids))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::variant_filter::{VariantFilterConfig, VariantFilterRunner};
    use std::io::Write;

    fn runner(qc_path: &str) -> VariantFilterRunner {
        VariantFilterRunner::new(VariantFilterConfig {
            qc_samples_file: Some(qc_path.to_owned()),
            ..VariantFilterConfig::default()
        })
    }

    #[test]
    fn a_fam_qc_file_keeps_iids_and_an_include_omission_does_not_drop_them() {
        let source = vec![
            "SAMPLE_A".to_owned(),
            "SAMPLE_B".to_owned(),
            "SAMPLE_C".to_owned(),
        ];
        let mut file = tempfile::NamedTempFile::new().expect("temp fam");
        writeln!(
            file,
            "FAM001A SAMPLE_A 0 0 1 -9\nFAM001B SAMPLE_B 0 0 2 -9\n"
        )
        .expect("write fam");
        let path = file.path().to_str().expect("utf8");
        let qc = runner(path)
            .resolve_qc_sample_set(&source, &["SAMPLE_B".to_owned()], &HashSet::new())
            .expect("qc set")
            .expect("file was set");
        assert_eq!(qc, vec!["SAMPLE_A".to_owned(), "SAMPLE_B".to_owned()]);
    }

    #[test]
    fn an_empty_qc_intersection_names_the_flag_path_and_example_ids() {
        let source = vec!["SAMPLE_A".to_owned()];
        let mut file = tempfile::NamedTempFile::new().expect("temp list");
        writeln!(file, "NOBODY\n").expect("write list");
        let path = file.path().to_str().expect("utf8");
        let err = runner(path)
            .resolve_qc_sample_set(&source, &source, &HashSet::new())
            .expect_err("no overlap");
        let msg = err.to_string();
        assert!(msg.contains("No QC samples remain"), "{msg}");
        assert!(msg.contains("--qc-samples"), "{msg}");
        assert!(msg.contains(path), "{msg}");
        assert!(msg.contains("NOBODY"), "{msg}");
        assert!(msg.contains("SAMPLE_A"), "{msg}");
        assert!(
            !msg.contains("--exclude-samples"),
            "a pure miss must not name an exclude file that was not passed: {msg}"
        );
    }

    #[test]
    fn a_mixed_qc_file_quotes_the_absent_id_not_the_present_one() {
        let source = vec!["SAMPLE_A".to_owned(), "SAMPLE_B".to_owned()];
        let mut file = tempfile::NamedTempFile::new().expect("temp list");
        writeln!(file, "SAMPLE_A\nNOBODY\n").expect("write list");
        let path = file.path().to_str().expect("utf8");
        let excluded = HashSet::from(["SAMPLE_A".to_owned()]);
        let err = runner(path)
            .resolve_qc_sample_set(&source, &source, &excluded)
            .expect_err("the only present QC id is excluded");
        let msg = err.to_string();
        assert!(msg.contains("No QC samples remain"), "{msg}");
        assert!(msg.contains("--qc-samples"), "{msg}");
        assert!(msg.contains(path), "{msg}");
        assert!(
            msg.contains("requested 'NOBODY'"),
            "the miss is the absent file id, in file order: {msg}"
        );
        assert!(
            !msg.contains("requested 'SAMPLE_A'"),
            "a present dataset id must not be the requested miss: {msg}"
        );
    }

    #[test]
    fn excluding_the_only_qc_match_names_the_exclude_not_a_requested_miss() {
        let source = vec!["SAMPLE_A".to_owned(), "SAMPLE_B".to_owned()];
        let mut file = tempfile::NamedTempFile::new().expect("temp list");
        writeln!(file, "SAMPLE_A\n").expect("write list");
        let path = file.path().to_str().expect("utf8");
        let excluded = HashSet::from(["SAMPLE_A".to_owned()]);
        let err = runner(path)
            .resolve_qc_sample_set(&source, &source, &excluded)
            .expect_err("exclude dropped the only matching QC id");
        let msg = err.to_string();
        assert!(msg.contains("No QC samples remain"), "{msg}");
        assert!(msg.contains("--qc-samples"), "{msg}");
        assert!(msg.contains(path), "{msg}");
        assert!(
            msg.contains("--exclude-samples removed the remaining QC cohort"),
            "{msg}"
        );
        assert!(
            msg.contains("which include 'SAMPLE_A'"),
            "a dataset id is a member, not the requested miss: {msg}"
        );
        assert!(
            !msg.contains("requested 'SAMPLE_A'") && !msg.contains("requested 'SAMPLE_B'"),
            "a present id must not be quoted as the miss: {msg}"
        );
    }
}
