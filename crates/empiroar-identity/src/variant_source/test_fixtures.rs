//! An `ld-prune` output tree written through any backend, in the layout and
//! envelope shape `ld-prune` produces.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use empiroar_storage::StorageBackend;
use serde_json::json;

type StorageResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

/// Every fixture run lasts one minute: its envelope is written at
/// `created_at + 60s`.
pub(super) const RUN_SECONDS: f64 = 60.0;

pub(super) struct PruneTree {
    pub(super) storage: Arc<dyn StorageBackend>,
    pub(super) root: String,
}

/// One `per_chromosome` row: `receipt` is `None` for a write-time skip.
pub(super) struct Row<'a> {
    pub(super) chrom: &'a str,
    pub(super) receipt: Option<&'a str>,
}

pub(super) fn written(chrom: &str) -> Row<'_> {
    Row {
        chrom,
        receipt: Some(""),
    }
}

pub(super) fn skipped(chrom: &str) -> Row<'_> {
    Row {
        chrom,
        receipt: None,
    }
}

impl PruneTree {
    pub(super) fn new(storage: Arc<dyn StorageBackend>, root: &str) -> Self {
        Self {
            storage,
            root: root.to_string(),
        }
    }

    pub(super) fn path(&self, relative: &str) -> String {
        self.storage.join_path(&self.root, relative)
    }

    pub(super) fn partition_file(sample_set: &str, chrom: &str, name: &str) -> String {
        format!("sample_set_id={sample_set}/chrom={chrom}/{name}")
    }

    pub(super) fn write(&self, relative: &str, body: &str) {
        self.storage
            .write_file(&self.path(relative), body.as_bytes().to_vec())
            .unwrap();
    }

    pub(super) fn prune_in(&self, sample_set: &str, chrom: &str, body: &str) {
        self.write(&Self::partition_file(sample_set, chrom, "prune.in"), body);
    }

    pub(super) fn claim(&self, sample_set: &str, chrom: &str, body: &str) {
        self.write(&Self::partition_file(sample_set, chrom, ".claim"), body);
    }

    /// An envelope whose written rows point at the partition's own
    /// `prune.in` unless the row names another receipt.
    pub(super) fn envelope(
        &self,
        run_id: &str,
        created_at: &str,
        status: &str,
        targets: &[&str],
        sample_sets: &[(&str, &[Row<'_>])],
    ) {
        self.envelope_lasting(
            run_id,
            created_at,
            Some(RUN_SECONDS),
            status,
            targets,
            sample_sets,
        );
    }

    /// [`Self::envelope`] with `duration_seconds` as given; `None` omits it.
    pub(super) fn envelope_lasting(
        &self,
        run_id: &str,
        created_at: &str,
        duration_seconds: Option<f64>,
        status: &str,
        targets: &[&str],
        sample_sets: &[(&str, &[Row<'_>])],
    ) {
        let sample_sets: Vec<_> = sample_sets
            .iter()
            .map(|(sample_set, rows)| {
                let per_chromosome: Vec<_> = rows
                    .iter()
                    .map(|row| {
                        let (prune_in, prune_out, clusters) = match row.receipt {
                            None => (String::new(), String::new(), String::new()),
                            Some(custom) => (
                                if custom.is_empty() {
                                    Self::partition_file(sample_set, row.chrom, "prune.in")
                                } else {
                                    custom.to_string()
                                },
                                Self::partition_file(sample_set, row.chrom, "prune.out"),
                                Self::partition_file(sample_set, row.chrom, "clusters.tsv"),
                            ),
                        };
                        json!([row.chrom, {
                            "input": 10, "qc_pass": 9, "kept": 3, "pruned": 6,
                            "prune_in_path": prune_in,
                            "prune_out_path": prune_out,
                            "clusters_path": clusters,
                        }])
                    })
                    .collect();
                json!({
                    "sample_set_id": sample_set,
                    "total_kept": 3,
                    "per_chromosome": per_chromosome,
                })
            })
            .collect();
        let mut envelope = json!({
            "analysis_type": "ld-prune",
            "run_id": run_id,
            "created_at": created_at,
            "status": status,
            "output_root": self.root,
            "analysis_specific": {
                "parameters": { "target_chromosomes": targets, "write_mode": "append-skip-existing" },
                "sample_sets": sample_sets,
                "skipped_partitions": 0,
            },
        });
        if let Some(seconds) = duration_seconds {
            envelope["duration_seconds"] = json!(seconds);
        }
        self.write(
            &format!("metadata/ld_prune_run__{run_id}.jsonl"),
            &format!("{envelope}\n"),
        );
    }
}

/// Delegates to `inner` and counts `read_file` and `list_directory` calls
/// per path. Each read first sleeps `read_delay`, so concurrent callers
/// overlap.
pub(super) struct CountingBackend {
    pub(super) inner: Arc<dyn StorageBackend>,
    pub(super) reads: Mutex<HashMap<String, usize>>,
    pub(super) lists: Mutex<HashMap<String, usize>>,
    pub(super) read_delay: Duration,
}

impl CountingBackend {
    pub(super) fn new(inner: Arc<dyn StorageBackend>) -> Self {
        Self {
            inner,
            reads: Mutex::new(HashMap::new()),
            lists: Mutex::new(HashMap::new()),
            read_delay: Duration::ZERO,
        }
    }

    pub(super) fn slow(inner: Arc<dyn StorageBackend>, read_delay: Duration) -> Self {
        Self {
            read_delay,
            ..Self::new(inner)
        }
    }

    pub(super) fn reads_of(&self, path: &str) -> usize {
        self.reads.lock().unwrap().get(path).copied().unwrap_or(0)
    }

    pub(super) fn listings(&self) -> HashMap<String, usize> {
        self.lists.lock().unwrap().clone()
    }
}

fn count(counts: &Mutex<HashMap<String, usize>>, path: &str) {
    *counts.lock().unwrap().entry(path.to_string()).or_default() += 1;
}

impl StorageBackend for CountingBackend {
    fn exists(&self, path: &str) -> StorageResult<bool> {
        self.inner.exists(path)
    }
    fn list_directory(&self, path: &str) -> StorageResult<Vec<String>> {
        count(&self.lists, path);
        self.inner.list_directory(path)
    }
    fn is_directory(&self, path: &str) -> StorageResult<bool> {
        self.inner.is_directory(path)
    }
    fn create_dir_all(&self, path: &str) -> StorageResult<()> {
        self.inner.create_dir_all(path)
    }
    fn remove_dir_all(&self, path: &str) -> StorageResult<()> {
        self.inner.remove_dir_all(path)
    }
    fn remove_file(&self, path: &str) -> StorageResult<()> {
        self.inner.remove_file(path)
    }
    fn supports_exact_file_removal(&self) -> bool {
        self.inner.supports_exact_file_removal()
    }
    fn write_file(&self, path: &str, data: Vec<u8>) -> StorageResult<()> {
        self.inner.write_file(path, data)
    }
    fn read_file(&self, path: &str) -> StorageResult<Vec<u8>> {
        count(&self.reads, path);
        std::thread::sleep(self.read_delay);
        self.inner.read_file(path)
    }
    fn copy_file_to_local(&self, source_path: &str, destination_path: &Path) -> StorageResult<()> {
        self.inner.copy_file_to_local(source_path, destination_path)
    }
    fn file_exists(&self, path: &str) -> StorageResult<bool> {
        self.inner.file_exists(path)
    }
    fn has_parquet_files(&self, path: &str) -> StorageResult<bool> {
        self.inner.has_parquet_files(path)
    }
    fn join_path(&self, base: &str, component: &str) -> String {
        self.inner.join_path(base, component)
    }
    fn list_all_objects_with_prefix(&self, prefix: &str) -> StorageResult<Vec<String>> {
        self.inner.list_all_objects_with_prefix(prefix)
    }
}
