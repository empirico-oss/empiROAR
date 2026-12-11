//! Determinism of intra-chromosome parallel partition writing.
//!
//! `write_chrom_partitions_with_mappings` writes a chromosome's part files
//! concurrently across the rayon pool. This test proves the output is
//! independent of the thread count: writing the same single-chromosome source
//! at 1 thread and at 8 threads must produce byte-identical `part-*.parquet`
//! files and identical file mappings. File names are a pure function of the
//! file index, so completion order must not leak into the result.

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use croaring::Bitmap;
use empiroar_convert::optimize_layout::{ReorderingGenotypeSource, SamplePermutation};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::genotype_source::{GenotypeBatch, GenotypeBatchSource};
use empiroar_genotype_io::parquet_utils::variant_info::RoarVariantInfo;
use empiroar_genotype_io::parquet_utils::{
    make_genotypes_schema, write_chrom_partitions_with_mappings,
    write_chrom_partitions_with_mappings_with_storage, ChromosomeFileMapping, OrientedVariantRow,
    ParquetSerializingSource, VariantMetadata,
};
use empiroar_identity::sample_utils::SampleIndex;
use empiroar_storage::{LocalStorageBackend, StorageBackend};
use tempfile::TempDir;

/// Single-chromosome source with a deterministic per-variant carrier pattern,
/// large enough (with small file sizing) to span many part files so the
/// parallel write loop actually fans out.
struct ManyVariantSource {
    chrom: String,
    total: usize,
}

impl GenotypeBatchSource for ManyVariantSource {
    fn next_batch(
        &self,
        chrom: &str,
        start: usize,
        count: usize,
    ) -> std::io::Result<GenotypeBatch> {
        if chrom != self.chrom {
            return Ok(GenotypeBatch::default());
        }
        let end = (start + count).min(self.total);
        if start >= end {
            return Ok(GenotypeBatch::default());
        }
        let rows = (start..end)
            .map(|i| {
                let pos = 10_000 + i as u32;
                let id = format!("{}:{}:A:T", self.chrom, pos);
                // Vary carriers by position so files differ from one another
                // (a constant pattern could mask an index/offset bug).
                let mut hets = Bitmap::new();
                hets.add((i % 7) as u32);
                let mut alt_homs = Bitmap::new();
                alt_homs.add(7 + (i % 3) as u32);
                OrientedVariantRow::new(
                    VariantMetadata {
                        chrom: self.chrom.clone(),
                        pos,
                        id: id.clone(),
                        ref_allele: "A".to_string(),
                        alt_allele: "T".to_string(),
                        info: RoarVariantInfo::empty(),
                    },
                    VariantOrientation::PROVISIONAL_PLINK,
                    ETXRoaringGenotype::from_bitmaps(
                        id,
                        hets,
                        alt_homs,
                        Bitmap::new(),
                        VariantOrientation::PROVISIONAL_PLINK,
                    ),
                )
            })
            .collect();
        Ok(GenotypeBatch::new(rows))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        vec![self.chrom.clone()]
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        if chrom == self.chrom {
            self.total
        } else {
            0
        }
    }

    fn get_sample_ids(&self) -> Vec<String> {
        (0..10).map(|i| format!("s{i}")).collect()
    }
}

/// Write the source's chromosome under a rayon pool of `num_threads` and
/// return the output directory plus the file mappings the writer reported.
fn write_with_threads(num_threads: usize, total: usize) -> (TempDir, Vec<ChromosomeFileMapping>) {
    let tmp = TempDir::new().expect("temp dir");
    let out = tmp.path().join("out");
    fs::create_dir_all(&out).expect("mkdir out");

    let source = ParquetSerializingSource::new(ManyVariantSource {
        chrom: "chr21".to_string(),
        total,
    });
    // Small files so `total` variants span many part files (fan-out).
    let options = GenotypeShardWriteOptions {
        rows_per_batch: 8,
        batches_per_file: 2,
        ..Default::default()
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .expect("build pool");

    let summary = pool.install(|| {
        write_chrom_partitions_with_mappings(
            out.to_str().expect("utf8 path"),
            "chr21",
            0,
            make_genotypes_schema(),
            &source,
            &options,
        )
        .expect("write chrom partitions")
    });

    assert_eq!(summary.rows_written, total, "all variants must be written");
    // 200 variants / (8 * 2 = 16 per file) = 13 files.
    assert!(summary.files_written > 1, "test must span multiple files");

    (tmp, summary.file_mappings)
}

/// Sorted `(relative_path, bytes)` for every part file under a chrom dir.
fn read_part_files(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let chrom_dir = dir.join("out").join("chrom=chr21");
    let mut files: Vec<(String, Vec<u8>)> = fs::read_dir(&chrom_dir)
        .expect("read chrom dir")
        .map(|entry| {
            let path = entry.expect("dir entry").path();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .expect("utf8 file name")
                .to_string();
            (name, fs::read(&path).expect("read part file"))
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

#[test]
fn parallel_partition_write_is_thread_count_independent() {
    const TOTAL: usize = 200;

    let (dir_single, mappings_single) = write_with_threads(1, TOTAL);
    let (dir_multi, mappings_multi) = write_with_threads(8, TOTAL);

    // The writer returns mappings in file-index order; they must match exactly
    // regardless of the completion order of the parallel writes.
    assert_eq!(
        mappings_single, mappings_multi,
        "file mappings must be identical across thread counts"
    );

    let parts_single = read_part_files(dir_single.path());
    let parts_multi = read_part_files(dir_multi.path());

    assert_eq!(
        parts_single.len(),
        parts_multi.len(),
        "same number of part files"
    );
    for ((name_a, bytes_a), (name_b, bytes_b)) in parts_single.iter().zip(parts_multi.iter()) {
        assert_eq!(name_a, name_b, "part file names must match");
        assert_eq!(
            bytes_a, bytes_b,
            "part file {name_a} must be byte-identical across thread counts"
        );
    }
}

#[test]
fn empty_chromosome_writes_no_files_and_no_mappings() {
    // `num_files = variants_per_chrom.div_ceil(rows_per_file)` is 0 when the
    // chromosome is empty, so the parallel loop is `(0..0).into_par_iter()`.
    // This must be a clean no-op — no part files, no mappings, zero rows — not
    // a panic or a spurious empty file.
    let tmp = TempDir::new().expect("temp dir");
    let out = tmp.path().join("out");
    fs::create_dir_all(&out).expect("mkdir out");

    let source = ParquetSerializingSource::new(ManyVariantSource {
        chrom: "chr21".to_string(),
        total: 0,
    });
    let options = GenotypeShardWriteOptions {
        rows_per_batch: 8,
        batches_per_file: 2,
        ..Default::default()
    };

    let summary = write_chrom_partitions_with_mappings(
        out.to_str().expect("utf8 path"),
        "chr21",
        0,
        make_genotypes_schema(),
        &source,
        &options,
    )
    .expect("empty chromosome must not error");

    assert_eq!(summary.rows_written, 0, "no rows for an empty chromosome");
    assert_eq!(
        summary.files_written, 0,
        "no part files for an empty chromosome"
    );
    assert!(
        summary.file_mappings.is_empty(),
        "no file mappings for an empty chromosome"
    );
}

/// `StorageBackend` that forwards to a real local backend but fails
/// `write_file` for a chosen set of `part-*.parquet` output indices. Used to
/// prove a per-file write failure surfaces as an `Err` from the parallel loop
/// rather than being silently swallowed by one of the concurrent workers.
struct FailingWriteBackend {
    inner: LocalStorageBackend,
    /// Fail `write_file` for these `part-{idx}.parquet` files.
    fail_indices: Vec<usize>,
}

impl FailingWriteBackend {
    fn should_fail(&self, path: &str) -> bool {
        self.fail_indices
            .iter()
            .any(|idx| path.ends_with(&format!("part-{idx}.parquet")))
    }
}

impl StorageBackend for FailingWriteBackend {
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
        if self.should_fail(path) {
            return Err(format!("injected write failure for {path}").into());
        }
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
    fn list_all_objects_with_prefix(
        &self,
        prefix: &str,
    ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        self.inner.list_all_objects_with_prefix(prefix)
    }
}

#[test]
fn per_file_write_failure_propagates_as_error() {
    // The parallel loop collects into `io::Result<Vec<_>>`, so any single
    // file's write error must fail the whole chromosome write. rayon's
    // `collect::<Result>()` does not guarantee *which* error wins when several
    // files fail concurrently (verified empirically), so we only assert that
    // the call errors — not the specific message. Failing two files (an early
    // and a late index) exercises the multi-error path.
    let tmp = TempDir::new().expect("temp dir");
    let out = tmp.path().join("out");
    fs::create_dir_all(&out).expect("mkdir out");

    let source = ParquetSerializingSource::new(ManyVariantSource {
        chrom: "chr21".to_string(),
        total: 200,
    });
    let options = GenotypeShardWriteOptions {
        rows_per_batch: 8,
        batches_per_file: 2,
        ..Default::default()
    };
    let storage = FailingWriteBackend {
        inner: LocalStorageBackend::new(),
        fail_indices: vec![2, 9],
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .expect("build pool");

    let result = pool.install(|| {
        write_chrom_partitions_with_mappings_with_storage(
            out.to_str().expect("utf8 path"),
            "chr21",
            0,
            make_genotypes_schema(),
            &source,
            &options,
            &storage,
        )
    });

    assert!(
        result.is_err(),
        "a per-file write failure must fail the whole chromosome write, not be swallowed"
    );
}

/// Identity permutation over `sample_ids`: keeps every sample in place, so a
/// `ReorderingGenotypeSource` wrapping it is a pass-through in *value* while
/// still exercising the decorator's concurrent `next_batch` path.
fn identity_permutation(sample_ids: &[String]) -> SamplePermutation {
    let master = SampleIndex::from_borrowed(sample_ids);
    SamplePermutation::from_groups(vec![sample_ids.to_vec()], &master)
        .expect("identity permutation over the master sample list")
}

/// Like `read_part_files` but for a caller-provided output dir path.
fn read_part_files_at(out_dir: &Path) -> Vec<(String, Vec<u8>)> {
    let chrom_dir = out_dir.join("chrom=chr21");
    let mut files: Vec<(String, Vec<u8>)> = fs::read_dir(&chrom_dir)
        .expect("read chrom dir")
        .map(|entry| {
            let path = entry.expect("dir entry").path();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .expect("utf8 file name")
                .to_string();
            (name, fs::read(&path).expect("read part file"))
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

/// Write the chromosome through the real roar-path decorator
/// (`ReorderingGenotypeSource`) under a `num_threads` pool and return the
/// output dir plus reported mappings.
fn write_reordered_with_threads(
    num_threads: usize,
    total: usize,
) -> (TempDir, PathBuf, Vec<ChromosomeFileMapping>) {
    let tmp = TempDir::new().expect("temp dir");
    let out = tmp.path().join("out");
    fs::create_dir_all(&out).expect("mkdir out");

    let base = ManyVariantSource {
        chrom: "chr21".to_string(),
        total,
    };
    let permutation = identity_permutation(&base.get_sample_ids());
    let reordered = ReorderingGenotypeSource::wrap(base, permutation);
    let source = ParquetSerializingSource::new(reordered);

    let options = GenotypeShardWriteOptions {
        rows_per_batch: 8,
        batches_per_file: 2,
        ..Default::default()
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .expect("build pool");

    let summary = pool.install(|| {
        write_chrom_partitions_with_mappings(
            out.to_str().expect("utf8 path"),
            "chr21",
            0,
            make_genotypes_schema(),
            &source,
            &options,
        )
        .expect("write chrom partitions")
    });

    assert_eq!(summary.rows_written, total, "all variants must be written");
    assert!(summary.files_written > 1, "test must span multiple files");

    (tmp, out, summary.file_mappings)
}

#[test]
fn parallel_write_through_reordering_decorator_is_thread_count_independent() {
    // The production roar->roar path wraps the source in
    // `ReorderingGenotypeSource` (and `MinorEncodingSource`) before the
    // parallel writer drives it with concurrent per-file `next_batch` calls.
    // The bare-source determinism test doesn't exercise that stack, so this
    // guards the decorator itself against smuggling in shared mutable state
    // (e.g. a future `RefCell`): writing through it at 1 vs 8 threads must
    // still be byte-identical.
    const TOTAL: usize = 200;

    let (_dir_single, out_single, mappings_single) = write_reordered_with_threads(1, TOTAL);
    let (_dir_multi, out_multi, mappings_multi) = write_reordered_with_threads(8, TOTAL);

    assert_eq!(
        mappings_single, mappings_multi,
        "file mappings must be identical across thread counts through the reordering decorator"
    );

    let parts_single = read_part_files_at(&out_single);
    let parts_multi = read_part_files_at(&out_multi);
    assert_eq!(
        parts_single.len(),
        parts_multi.len(),
        "same number of part files"
    );
    for ((name_a, bytes_a), (name_b, bytes_b)) in parts_single.iter().zip(parts_multi.iter()) {
        assert_eq!(name_a, name_b, "part file names must match");
        assert_eq!(
            bytes_a, bytes_b,
            "part file {name_a} must be byte-identical across thread counts"
        );
    }
}
