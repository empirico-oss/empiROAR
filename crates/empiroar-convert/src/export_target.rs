//! The files an export writes, checked once before its input is opened.
//!
//! `error-if-exists` refuses when any member is present, so a rerun into an
//! existing export changes no byte of it. `overwrite` checks nothing: each
//! exporter replaces its own files, and `--to pgen` deletes the old `.pgen`
//! before publishing the new set.
//!
//! `--to pgen` is checked by its fileset publisher instead, which claims the
//! prefix and refuses an existing member before the input is opened; checking
//! here as well would cost each member a second existence check.

use std::error::Error;

use empiroar_storage::{create_storage_backend, is_remote, StorageBackend, WriteMode};

use crate::run::ConvertOutputFormat;

pub(crate) struct ExportTarget {
    format: ConvertOutputFormat,
    members: Vec<String>,
}

impl ExportTarget {
    /// PLINK names a prefix of three files; VCF, BGEN and TSV name one.
    ///
    /// A remote PLINK or TSV target has no members to check: those exporters
    /// refuse an object-store destination before they open the input.
    pub(crate) fn of(format: ConvertOutputFormat, output: &str) -> Self {
        let members = match format {
            ConvertOutputFormat::Plink | ConvertOutputFormat::Tsv if is_remote(output) => {
                Vec::new()
            }
            ConvertOutputFormat::Plink => fileset(output, ["bed", "bim", "fam"]),
            ConvertOutputFormat::Vcf | ConvertOutputFormat::Bgen | ConvertOutputFormat::Tsv => {
                vec![output.to_owned()]
            }
            ConvertOutputFormat::Pgen | ConvertOutputFormat::Roar => Vec::new(),
        };
        Self { format, members }
    }

    /// Refuse under `error-if-exists` when any member is already there. One
    /// existence check per member, and no I/O under `overwrite`.
    pub(crate) fn check(&self, mode: WriteMode) -> Result<(), Box<dyn Error>> {
        let Some(first) = self.members.first() else {
            return Ok(());
        };
        if mode == WriteMode::Overwrite {
            return Ok(());
        }
        let storage = create_storage_backend(first).map_err(|e| -> Box<dyn Error> { e })?;
        self.refuse_present(mode, storage.as_ref())
    }

    fn refuse_present(
        &self,
        mode: WriteMode,
        storage: &dyn StorageBackend,
    ) -> Result<(), Box<dyn Error>> {
        let mut present = Vec::new();
        for member in &self.members {
            let exists = storage.file_exists(member).map_err(|e| {
                format!("could not check whether the export target '{member}' exists: {e}")
            })?;
            if exists {
                present.push(member.as_str());
            }
        }
        if present.is_empty() {
            return Ok(());
        }
        Err(existing_export_refusal(self.format, &present, mode).into())
    }
}

/// The one refusal of an existing export target, whichever check found it.
pub(crate) fn existing_export_refusal(
    format: ConvertOutputFormat,
    present: &[&str],
    mode: WriteMode,
) -> String {
    let kind = match format {
        ConvertOutputFormat::Plink | ConvertOutputFormat::Pgen => "fileset",
        _ => "file",
    };
    format!(
        "convert {}: refusing to write over an existing {kind}: {} already exist(s). \
         --write-mode {mode} does not replace an export; pass --write-mode overwrite to \
         replace it, or choose another --output.",
        format.flag(),
        present.join(", ")
    )
}

fn fileset<const N: usize>(prefix: &str, extensions: [&str; N]) -> Vec<String> {
    extensions
        .iter()
        .map(|extension| format!("{prefix}.{extension}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use empiroar_storage::InMemoryStorageBackend;

    /// Counts existence checks against an in-memory store.
    #[derive(Default)]
    struct CountingStorage {
        inner: InMemoryStorageBackend,
        checks: AtomicUsize,
    }

    impl StorageBackend for CountingStorage {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.checks.fetch_add(1, Ordering::Relaxed);
            self.inner.exists(path)
        }
        fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.checks.fetch_add(1, Ordering::Relaxed);
            self.inner.file_exists(path)
        }
        fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
            self.inner.list_directory(path)
        }
        fn is_directory(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.checks.fetch_add(1, Ordering::Relaxed);
            self.inner.is_directory(path)
        }
        fn create_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.create_dir_all(path)
        }
        fn remove_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.remove_file(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            true
        }
        fn write_file(
            &self,
            path: &str,
            data: Vec<u8>,
        ) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.write_file(path, data)
        }
        fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source_path: &str,
            destination_path: &std::path::Path,
        ) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.copy_file_to_local(source_path, destination_path)
        }
        fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.inner.has_parquet_files(path)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
        fn list_all_objects_with_prefix(
            &self,
            prefix: &str,
        ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
            self.inner.list_all_objects_with_prefix(prefix)
        }
    }

    /// Each export with the existence checks convert makes for it. PGEN's
    /// three are made by its publisher instead (`empiroar-pgen`'s export
    /// tests count them).
    const EXPORTS: [(ConvertOutputFormat, &str, usize); 5] = [
        (ConvertOutputFormat::Plink, "/out/x", 3),
        (ConvertOutputFormat::Pgen, "/out/x", 0),
        (ConvertOutputFormat::Vcf, "/out/x.vcf.gz", 1),
        (ConvertOutputFormat::Bgen, "/out/x.bgen", 1),
        (ConvertOutputFormat::Tsv, "/out/x.tsv", 1),
    ];

    #[test]
    fn a_fresh_target_costs_one_existence_check_per_member() {
        for (format, output, checks) in EXPORTS {
            let storage = CountingStorage::default();
            ExportTarget::of(format, output)
                .refuse_present(WriteMode::ErrorIfExists, &storage)
                .expect("a fresh target is writable");
            assert_eq!(storage.checks.load(Ordering::Relaxed), checks, "{format:?}");
        }
    }

    /// `gs://` with no storage policy accepted: any attempt to build a backend
    /// would fail, so success proves no I/O.
    #[test]
    fn overwrite_checks_nothing() {
        for (format, output, _) in EXPORTS {
            ExportTarget::of(format, &format!("gs://b{output}"))
                .check(WriteMode::Overwrite)
                .unwrap_or_else(|e| panic!("{format:?}: {e}"));
        }
    }

    #[test]
    fn a_remote_target_of_a_local_only_export_is_left_to_the_exporter() {
        for format in [ConvertOutputFormat::Plink, ConvertOutputFormat::Tsv] {
            ExportTarget::of(format, "gs://b/out/x")
                .check(WriteMode::ErrorIfExists)
                .unwrap_or_else(|e| panic!("{format:?}: {e}"));
        }
    }

    #[test]
    fn any_present_member_of_a_fileset_is_refused_by_name() {
        let storage = CountingStorage::default();
        storage.write_file("/out/x.bim", b"old".to_vec()).unwrap();

        let error = ExportTarget::of(ConvertOutputFormat::Plink, "/out/x")
            .refuse_present(WriteMode::ErrorIfExists, &storage)
            .expect_err("a present member must be refused")
            .to_string();
        assert_eq!(
            error,
            "convert --to plink: refusing to write over an existing fileset: /out/x.bim \
             already exist(s). --write-mode error-if-exists does not replace an export; pass \
             --write-mode overwrite to replace it, or choose another --output."
        );
    }

    /// `gs://` with no storage policy accepted: building a backend would fail,
    /// so success proves the PGEN target costs convert no I/O at all.
    #[test]
    fn a_pgen_target_is_left_to_its_publisher() {
        ExportTarget::of(ConvertOutputFormat::Pgen, "gs://b/out/x")
            .check(WriteMode::ErrorIfExists)
            .expect("the publisher checks a PGEN target");
    }

    #[test]
    fn a_single_file_export_is_refused_when_its_file_exists() {
        let storage = CountingStorage::default();
        storage
            .write_file("gs://b/out/x.bgen", b"old".to_vec())
            .unwrap();
        let error = ExportTarget::of(ConvertOutputFormat::Bgen, "gs://b/out/x.bgen")
            .refuse_present(WriteMode::ErrorIfExists, &storage)
            .expect_err("an existing file must be refused")
            .to_string();
        assert!(
            error.contains("existing file: gs://b/out/x.bgen already exist(s)"),
            "{error}"
        );
    }
}
