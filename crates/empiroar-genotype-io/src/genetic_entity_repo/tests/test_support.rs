//! Shared fixtures for the genetic-entity repository tests.
//!
//! This file is `genetic_entity_repo::tests`. The harness filter names,
//! including the S3 I/O baseline, stay on that path.

use super::*;
use crate::genotype_call_serialization::PortableGenotypeSerializer;
use empiroar_identity::variant_utils::RegionalInterval;
use std::path::Path;

/// The remote-branch tests swap an in-memory object store into a
/// repository opened from a local dataset, so every fetch they issue
/// runs on the shared storage runtime — which this test binary, as its
/// own composition root, accepts first. All in-crate fixtures accept
/// the *same* policy: acceptance is idempotent for equal counts and
/// cargo runs this module's tests in parallel against the one
/// process-global owner, so a differing count would conflict by design.
/// The label is the call site: a test accepting a fixed count is
/// exactly that.
fn ensure_object_store_runtime() -> &'static empiroar_storage::StorageRuntime {
    empiroar_storage::configure_storage_policy(
        &empiroar_storage::StorageWorkers::from_call_site(2).expect("positive test budget"),
    )
    .expect("in-crate tests share one storage runtime policy");
    empiroar_storage::storage_runtime().expect("accepted above")
}
use bytes::Bytes;
use croaring::Bitmap;
use empiroar_core::cancel::Cancelled;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_identity::variant_utils::VariantFilter;
use futures::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    Result as ObjectStoreResult,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Mutex;
use tempfile::TempDir;

static DECODE_LOCK: Mutex<()> = Mutex::new(());

struct CheckpointTestGuard;

impl CheckpointTestGuard {
    fn configured(checkpoint: TestCheckpoint, occurrence: usize) -> Self {
        checkpoint_testing::configure(checkpoint, occurrence);
        Self
    }
}

impl Drop for CheckpointTestGuard {
    fn drop(&mut self) {
        checkpoint_testing::reset();
    }
}

fn run_isolated_child(child_test: &str) {
    let exact_name = format!("genetic_entity_repo::tests::{child_test}");
    let output = std::process::Command::new(std::env::current_exe().expect("test binary path"))
        .args([
            "--exact",
            exact_name.as_str(),
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .output()
        .expect("run isolated cancellation child test");
    assert!(
        output.status.success(),
        "isolated child {child_test} failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn assert_cancelled<T>(result: GenericResult<T>) {
    let error = result.err().expect("operation should be cancelled");
    assert!(
        error.downcast_ref::<Cancelled>().is_some(),
        "expected Cancelled, got: {error}"
    );
}

/// Create a small test dataset in a tempdir and return (tempdir, base_path, relative_file_path).
fn create_test_dataset() -> (TempDir, PathBuf, String) {
    let temp_dir = TempDir::new().expect("Failed to create temp dir");
    let dataset_path = temp_dir.path().to_path_buf();

    // Create a few test genotypes
    let sample_ids = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
    let genotypes: Vec<ETXRoaringGenotype> = (0..5)
        .map(|i| {
            let mut hets = Bitmap::new();
            hets.add(i % 3);
            ETXRoaringGenotype::from_bitmaps(
                format!("chr1:{}:A:T", 1000 + i),
                hets,
                Bitmap::new(),
                Bitmap::new(),
                empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
            )
        })
        .collect();

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(dataset_path.to_str().unwrap())
        .description("test")
        .rows_per_batch(5)
        .batches_per_file(1)
        .build()
        .expect("Failed to build test dataset");

    // Find the first parquet file relative path from metadata
    let metadata_path = dataset_path.join("metadata.json");
    let metadata: ParquetDatasetMetadata =
        serde_json::from_reader(std::fs::File::open(&metadata_path).unwrap()).unwrap();
    let relative_file = metadata.file_mappings[0].file_path.clone();

    (temp_dir, dataset_path, relative_file)
}

fn make_genotype(variant_id: &str, het: u32) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    g.hets.add(het);
    g
}

/// Builds a tiny multi-file ROAR fixture with 3 files of 2 variants each.
fn build_multi_file_dataset() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().expect("tempdir");
    let roar_dir = tmp.path().join("dataset.roar");

    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{:02}", i)).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..6)
        .map(|i| make_genotype(&format!("chr1:{}:A:G", 1000 + i * 1000), (i % 4) as u32))
        .collect();

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().expect("roar dir path"))
        .description("row-filter decode regression")
        .rows_per_batch(2)
        .batches_per_file(1)
        .build()
        .expect("build multi-file dataset");

    tmp
}

fn build_many_file_dataset(n_files: usize) -> tempfile::TempDir {
    let tmp = tempfile::tempdir().expect("tempdir");
    let roar_dir = tmp.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i:02}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_files)
        .map(|i| make_genotype(&format!("chr1:{}:A:G", 1000 + i * 10), (i % 4) as u32))
        .collect();

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().expect("roar dir path"))
        .description("many-file cancellation fixture")
        .rows_per_batch(1)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("build many-file dataset");
    tmp
}

fn build_large_dataset(n_variants: usize) -> tempfile::TempDir {
    let tmp = tempfile::tempdir().expect("tempdir");
    let roar_dir = tmp.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..512).map(|i| format!("S{:04}", i)).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|i| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + i as u32));
            g.hets.add((i % sample_ids.len()) as u32);
            g
        })
        .collect();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().expect("roar dir path"))
        .description("parallel decode runtime regression")
        .rows_per_batch(512)
        .batches_per_file(1)
        .build()
        .expect("build large dataset");
    tmp
}

/// Fixture for the S3 baseline: objects large enough that footer bytes are a
/// small fraction of the object, and multiple row groups per file so that
/// row-group selection has something to select.
///
/// `build_large_dataset` cannot be reused for this. It stages 512 samples and
/// one het per variant, which yields ~6 KB objects -- and at that size every
/// conclusion about remote reads inverts. A 32 KiB footer prefetch reads the
/// whole object; the footer is ~70% of all bytes transferred; and "download
/// the file instead" looks competitive because the file *is* roughly a
/// footer. Production parts of a dense imputed panel are 100-300 MB with
/// ~20 KB footers, so a fixture
/// must at least get the *ordering* of those magnitudes right.
///
/// Dense, *scattered* het sets are what buy the size. A roaring array
/// container costs 2 bytes per member, so `HETS_PER_VARIANT` dominates the row
/// width -- but only if the members do not form runs. An earlier revision of
/// this fixture strided the carriers arithmetically, which roaring stored as a
/// single run container: 4,096 variants x 1,500 carriers collapsed to 56 KB
/// objects, no larger than the run-free version. The carriers are hashed here
/// for that reason. `SAMPLES` is also kept well above `HETS_PER_VARIANT * 8`
/// so the container stays an array rather than flipping to a dense bitmap,
/// which would cap a row at `SAMPLES / 8` bytes regardless of carrier count.
#[cfg(feature = "s3-io-profiling")]
fn build_s3_baseline_dataset(n_variants: usize) -> (tempfile::TempDir, usize) {
    /// Samples in the fixture cohort.
    const SAMPLES: usize = 65_536;
    /// Set bits per variant. 2,000 x 2 bytes puts each row near 4 KB.
    const HETS_PER_VARIANT: usize = 2_000;
    /// Rows per row group.
    const ROWS_PER_GROUP: usize = 256;
    /// Row groups per file. Four is the low end of what a production result
    /// file carries, and pruning that cannot beat 1-of-4 will not beat
    /// 1-of-3 either.
    const GROUPS_PER_FILE: usize = 4;

    let tmp = tempfile::tempdir().expect("tempdir");
    let roar_dir = tmp.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..SAMPLES).map(|i| format!("S{:05}", i)).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|i| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + i as u32));
            // A multiplicative hash, so the carrier set is scattered rather
            // than a run, and differs per variant so the column encoding
            // cannot dedupe rows against each other.
            for h in 0..HETS_PER_VARIANT {
                let mixed = (h as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((i as u64).wrapping_mul(0x0000_0001_0000_01B3));
                g.hets.add((mixed % SAMPLES as u64) as u32);
            }
            g
        })
        .collect();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().expect("roar dir path"))
        .description("s3 read-path baseline")
        .rows_per_batch(ROWS_PER_GROUP)
        .batches_per_file(GROUPS_PER_FILE)
        .build()
        .expect("build s3 baseline dataset");
    (tmp, SAMPLES)
}

fn decode_all_blocks(blocks: &[BlockMetadata]) -> Vec<ETXRoaringGenotype> {
    let mut all = Vec::new();
    for block in blocks {
        let mut block_vars =
            ParquetGenotypeRepository::process_block_from_metadata(block).expect("decode block");
        all.append(&mut block_vars);
    }
    all
}

// Stage files are included, not submodules, so harness filters stay
// `genetic_entity_repo::tests::<test>`. The S3 baseline driver and the
// isolated cancellation children depend on that path. Included files share
// this module in both directions.
include!("loader_reads.rs");
include!("block_decode.rs");
include!("row_filter_decode.rs");
include!("block_planning.rs");
include!("remote_reads.rs");
include!("range_reads.rs");
include!("id_interval_reads.rs");
include!("repeated_paths.rs");
include!("class_overlap.rs");
