//! Which result tree the input root is, decided from its Hive directories.
//!
//! A single-variant GWAS tree starts at `sample_set_id=`. A meta-analysis tree
//! starts at `phenotype_id=` and has no sample-set level: a meta row pools
//! sample sets. The first directory level of the input root is enough. File
//! contents are not opened to decide.

use empiroar_storage::partition_columns::{CHROM, PHENOTYPE_ID, SAMPLE_SET_ID};
use empiroar_storage::StorageBackend;

use crate::error::FilterError;

/// The two trees `experimental gwas-filter` rewrites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultKind {
    /// `sample_set_id=*/phenotype_id=*/chrom=*`. Headline column `p_value`.
    Gwas,
    /// `phenotype_id=*/chrom=*`. Headline column `meta_p_value`.
    Meta,
}

impl ResultKind {
    /// Hive columns from the input root down to a leaf directory, in path order.
    pub fn input_levels(self) -> &'static [&'static str] {
        match self {
            Self::Gwas => &[SAMPLE_SET_ID, PHENOTYPE_ID, CHROM],
            Self::Meta => &[PHENOTYPE_ID, CHROM],
        }
    }

    /// Column the headline bound reads. Non-null and `<= --p-threshold`.
    pub fn p_value_column(self) -> &'static str {
        match self {
            Self::Gwas => "p_value",
            Self::Meta => "meta_p_value",
        }
    }

    /// Logical schema `--where` is compiled against, and the output row schema.
    pub fn logical_schema(self) -> arrow::datatypes::Schema {
        match self {
            Self::Gwas => empiroar_gwas::results_repo::gwas_results_schema(),
            Self::Meta => empiroar_gwas::meta::meta_results_schema(),
        }
    }
}

/// Classify `root` from the directory names directly under it.
///
/// A `sample_set_id=` child is a GWAS tree. A `phenotype_id=` child, with no
/// sample-set child, is a meta tree. Both present, or neither, is an error:
/// the command does not guess. `metadata/` and other non-partition children
/// are ignored. A listed name is a directory: `list_directory` returns
/// immediate children, and a partition segment is never a parquet file.
pub fn detect_kind(storage: &dyn StorageBackend, root: &str) -> Result<ResultKind, FilterError> {
    let entries = storage
        .list_directory(root)
        .map_err(|error| FilterError::Io {
            message: format!("list {root}: {error}"),
        })?;
    let mut gwas = false;
    let mut meta = false;
    for name in entries {
        if name.ends_with(".parquet") {
            continue;
        }
        if name.starts_with(&format!("{SAMPLE_SET_ID}=")) {
            gwas = true;
        } else if name.starts_with(&format!("{PHENOTYPE_ID}=")) {
            meta = true;
        }
    }
    match (gwas, meta) {
        (true, false) => Ok(ResultKind::Gwas),
        (false, true) => Ok(ResultKind::Meta),
        (true, true) => Err(FilterError::AmbiguousTree {
            path: root.to_string(),
        }),
        (false, false) => Err(FilterError::UnrecognizedTree {
            path: root.to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    struct MapStorage {
        dirs: std::collections::BTreeSet<String>,
        children: std::collections::BTreeMap<String, Vec<String>>,
    }

    impl MapStorage {
        fn new(paths: &[&str]) -> Self {
            let mut dirs = std::collections::BTreeSet::new();
            let mut children: std::collections::BTreeMap<String, Vec<String>> =
                std::collections::BTreeMap::new();
            for path in paths {
                dirs.insert((*path).to_string());
                if let Some((parent, name)) = path.rsplit_once('/') {
                    children
                        .entry(parent.to_string())
                        .or_default()
                        .push(name.to_string());
                }
            }
            Self { dirs, children }
        }
    }

    type BoxError = Box<dyn Error + Send + Sync>;

    impl StorageBackend for MapStorage {
        fn exists(&self, path: &str) -> Result<bool, BoxError> {
            Ok(self.dirs.contains(path))
        }

        fn list_directory(&self, path: &str) -> Result<Vec<String>, BoxError> {
            Ok(self.children.get(path).cloned().unwrap_or_default())
        }

        fn is_directory(&self, path: &str) -> Result<bool, BoxError> {
            Ok(self.dirs.contains(path))
        }

        fn create_dir_all(&self, _path: &str) -> Result<(), BoxError> {
            Ok(())
        }

        fn remove_dir_all(&self, _path: &str) -> Result<(), BoxError> {
            Ok(())
        }

        fn remove_file(&self, _path: &str) -> Result<(), BoxError> {
            Ok(())
        }

        fn supports_exact_file_removal(&self) -> bool {
            false
        }

        fn write_file(&self, _path: &str, _data: Vec<u8>) -> Result<(), BoxError> {
            Ok(())
        }

        fn read_file(&self, _path: &str) -> Result<Vec<u8>, BoxError> {
            Ok(Vec::new())
        }

        fn copy_file_to_local(
            &self,
            _source_path: &str,
            _destination_path: &std::path::Path,
        ) -> Result<(), BoxError> {
            Ok(())
        }

        fn file_exists(&self, _path: &str) -> Result<bool, BoxError> {
            Ok(false)
        }

        fn has_parquet_files(&self, _path: &str) -> Result<bool, BoxError> {
            Ok(false)
        }

        fn join_path(&self, base: &str, component: &str) -> String {
            format!("{}/{}", base.trim_end_matches('/'), component)
        }

        fn list_all_objects_with_prefix(&self, _prefix: &str) -> Result<Vec<String>, BoxError> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn sample_set_root_is_gwas_and_phenotype_root_is_meta() {
        let gwas = MapStorage::new(&["in/sample_set_id=ss"]);
        assert_eq!(detect_kind(&gwas, "in").unwrap(), ResultKind::Gwas);
        let meta = MapStorage::new(&["in/phenotype_id=bmi", "in/metadata"]);
        assert_eq!(detect_kind(&meta, "in").unwrap(), ResultKind::Meta);
    }

    #[test]
    fn both_levels_are_ambiguous_and_neither_is_unrecognized() {
        let both = MapStorage::new(&["in/sample_set_id=ss", "in/phenotype_id=bmi"]);
        assert!(matches!(
            detect_kind(&both, "in").unwrap_err(),
            FilterError::AmbiguousTree { .. }
        ));
        let empty = MapStorage::new(&["in/metadata"]);
        assert!(matches!(
            detect_kind(&empty, "in").unwrap_err(),
            FilterError::UnrecognizedTree { .. }
        ));
    }
}
