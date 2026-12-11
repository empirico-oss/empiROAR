use std::collections::HashSet;
use std::error::Error;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use empiroar_storage::{LocalStorageBackend, StorageBackend};

use super::{preflight_existing_partitions, GwasConfig};

/// Wraps a real backend and counts recursive prefix listings, so "the
/// in-memory path issues no LIST" is executable rather than asserted in prose.
///
/// Only the methods this test module exercises are delegated: the recursive
/// listing (counted) plus the plain filesystem operations. The two
/// concurrent-commit methods, `read_file_with_version` and
/// `write_file_conditional`, are deliberately *not* delegated — they keep the
/// `StorageBackend` default bodies, which return an "unsupported by
/// CountingBackend" error. Nothing on the preflight path calls them, and
/// leaving them undelegated means a future caller that does fails loudly
/// instead of silently exercising the local backend.
///
/// This duplicates the `CountingBackend` in `empiroar_sumstats::parquet_source`
/// (private to that crate's test module). `empiroar-storage` exposes no
/// reusable counting `StorageBackend`: `InMemoryStorageBackend` records
/// contents but not call counts, and `s3_io_profiling` does count LISTs but
/// decorates `ObjectStore`, not `StorageBackend`, and is a no-op unless the
/// `s3-io-profiling` feature is on. Promoting a shared test double into
/// `empiroar-storage`'s public surface is out of scope for a perf change.
struct CountingBackend {
    inner: LocalStorageBackend,
    listings: AtomicUsize,
    listed_objects: AtomicUsize,
}

impl CountingBackend {
    fn new() -> Self {
        CountingBackend {
            inner: LocalStorageBackend::new(),
            listings: AtomicUsize::new(0),
            listed_objects: AtomicUsize::new(0),
        }
    }

    fn listings(&self) -> usize {
        self.listings.load(Ordering::SeqCst)
    }

    /// Objects the listings had to enumerate. This, not the call count, is
    /// what a growing output prefix inflates.
    fn listed_objects(&self) -> usize {
        self.listed_objects.load(Ordering::SeqCst)
    }
}

impl StorageBackend for CountingBackend {
    fn list_all_objects_with_prefix(
        &self,
        prefix: &str,
    ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        self.listings.fetch_add(1, Ordering::SeqCst);
        let objects = self.inner.list_all_objects_with_prefix(prefix)?;
        self.listed_objects
            .fetch_add(objects.len(), Ordering::SeqCst);
        Ok(objects)
    }

    fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.exists(path)
    }
    fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        self.inner.list_directory(path)
    }
    fn is_directory(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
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
        self.inner.supports_exact_file_removal()
    }
    fn write_file(&self, path: &str, data: Vec<u8>) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.write_file(path, data)
    }
    fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        self.inner.read_file(path)
    }
    fn copy_file_to_local(
        &self,
        source_path: &str,
        destination_path: &Path,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.copy_file_to_local(source_path, destination_path)
    }
    fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.file_exists(path)
    }
    fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.has_parquet_files(path)
    }
    fn join_path(&self, base: &str, component: &str) -> String {
        self.inner.join_path(base, component)
    }
}

/// A [`GwasConfig`] carrying only the field
/// [`preflight_existing_partitions`] branches on. The 50-field literal lives
/// in `crate::test_support` so this crate has one test-only `GwasConfig`
/// builder rather than one per test module.
fn config_for(output_path: &str, return_results_in_memory: bool) -> GwasConfig {
    let mut config = crate::test_support::minimal_gwas_config(output_path);
    config.return_results_in_memory = return_results_in_memory;
    config
}

fn gwas_partition_columns() -> Vec<String> {
    empiroar_storage::partition_columns::gwas_partition_column_names()
}

/// Write one GWAS-shaped leaf. The segment order is
/// [`gwas_partition_column_names`](empiroar_storage::partition_columns::gwas_partition_column_names)'
/// order — `sample_set_id/phenotype_id/chrom` — because partition-key
/// extraction matches segments positionally and rejects any other order.
fn write_gwas_leaf(root: &Path, sample_set: &str, chrom: &str, phenotype: &str) {
    let dir = root
        .join(format!("sample_set_id={sample_set}"))
        .join(format!("phenotype_id={phenotype}"))
        .join(format!("chrom={chrom}"));
    std::fs::create_dir_all(&dir).expect("create partition dir");
    std::fs::write(dir.join("part-00000000.parquet"), b"dummy").expect("write part file");
}

/// The whole decision, driven the way `execute_gwas_analysis` drives it: the
/// only input is a [`GwasConfig`], so this test fails if the gate stops
/// keying on `return_results_in_memory`.
///
/// Both arms are load-bearing. Asserting only "no listing when capturing in
/// memory" would also pass if the scan had been disabled everywhere, silently
/// breaking `--write-mode append-skip-existing` and `error-if-exists`; the
/// persisted arm runs against the same directory and the same double, so the
/// pair pins the gate to `return_results_in_memory` alone.
///
/// The `Option` is asserted too, not just the count: `None` and
/// `Some(empty)` are different answers ("did not look" vs "looked, found
/// nothing") and both consumers downstream read emptiness as "nothing
/// exists".
#[test]
fn scan_is_gated_on_the_configs_in_memory_flag() {
    let temp = tempfile::tempdir().expect("temp dir");
    write_gwas_leaf(temp.path(), "all_samples", "chr1", "ldl");
    let root = temp.path().to_string_lossy().to_string();
    let columns = gwas_partition_columns();

    let persisted = CountingBackend::new();
    let found = preflight_existing_partitions(&config_for(&root, false), &columns, &persisted)
        .expect("the persisted scan must succeed against a readable local prefix");
    assert_eq!(
        persisted.listings(),
        1,
        "the persisted path must still scan the output prefix exactly once"
    );
    assert_eq!(
        found,
        Some(HashSet::from([
            "sample_set_id=all_samples/phenotype_id=ldl/chrom=chr1".to_string()
        ])),
        "the gate must not alter what the persisted path discovers"
    );

    let in_memory = CountingBackend::new();
    let found = preflight_existing_partitions(&config_for(&root, true), &columns, &in_memory)
        .expect("skipping the scan cannot fail");
    assert_eq!(
        in_memory.listings(),
        0,
        "the in-memory capture path writes no partition, so it must issue no listing"
    );
    assert!(
        found.is_none(),
        "not scanning must report `None` (did not look), never `Some(empty)`: {found:?}"
    );
}

/// The scan sees the conditional-loci writers' own output but extracts no
/// partition key from it, which is why dropping the `error-if-exists` check on
/// the in-memory path costs nothing against output that path produces.
///
/// Scope, stated plainly: the fixture is a hand-written copy of the layout
/// documented in `docs/user-guide/gwas-conditional.md`
/// (`conditional_loci/<label>_<pheno>_<sample_set>_<run_id>/per_round/
/// sample_set_id=<id>/condition_num=<n>/`). It is *not* built from the
/// production path builders — `run_output_dir`, `per_round_dataset_root` and
/// `summary_dataset_root` are private to `conditional_loci::runner` and take a
/// `ConditionalLociConfig` — so this test does **not** guarantee that a future
/// change to those builders keeps the property. It pins the narrower claim:
/// a leading path segment that is not `sample_set_id=` yields no partition
/// key, no matter how many objects sit under it.
#[test]
fn documented_conditional_loci_layout_yields_no_partition_keys() {
    let temp = tempfile::tempdir().expect("temp dir");
    let run_root = temp
        .path()
        .join("conditional_loci")
        .join("loci_ldl_all_samples_run123");
    for condition_num in 0..3 {
        let dir = run_root
            .join("per_round")
            .join("sample_set_id=all_samples")
            .join(format!("condition_num={condition_num}"));
        std::fs::create_dir_all(&dir).expect("create per-round dir");
        std::fs::write(dir.join("part-00000000.parquet"), b"dummy").expect("write part file");
    }
    let summary = run_root.join("summary").join("sample_set_id=all_samples");
    std::fs::create_dir_all(&summary).expect("create summary dir");
    std::fs::write(summary.join("part-00000000.parquet"), b"dummy").expect("write summary");

    let root = temp.path().to_string_lossy().to_string();
    let backend = CountingBackend::new();
    let found = preflight_existing_partitions(
        &config_for(&root, false),
        &gwas_partition_columns(),
        &backend,
    )
    .expect("the scan must succeed against a readable local prefix");

    assert_eq!(
        backend.listed_objects(),
        4,
        "the scan really did walk this run's own output"
    );
    assert_eq!(
        found,
        Some(HashSet::new()),
        "the prefix was scanned and yielded no GWAS partition key; got {found:?}"
    );
}
