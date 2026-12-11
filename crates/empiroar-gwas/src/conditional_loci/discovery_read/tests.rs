use super::super::{
    discover_from_candidates, discover_loci, DiscoveryParams, LocusRegion, LocusStrategy,
};
use super::*;
use arrow::record_batch::RecordBatch;
use std::sync::Arc;

fn discovery_params(strategy: LocusStrategy, buffer: u32) -> DiscoveryParams {
    DiscoveryParams {
        strategy,
        buffer_bp: buffer,
        extend_gap_bp: buffer,
        max_locus_span_bp: 10_000_000,
        locus_p_threshold: 5e-8,
        region_label: None,
    }
}

/// These tests stage objects into an in-memory object store and drive
/// the async read path, which needs the shared storage runtime: the
/// test accepts the shared in-crate policy and obtains the runtime
/// lazily from that record.
fn test_object_store_runtime() -> &'static empiroar_storage::StorageRuntime {
    crate::test_support::accept_test_storage_policy();
    empiroar_storage::storage_runtime().expect("built lazily from the accepted policy")
}

#[test]
fn discovery_batch_reader_finishes_active_batch_pass_after_cancellation() {
    if !crate::test_support::rerun_in_fresh_process(
        module_path!(),
        "discovery_batch_reader_finishes_active_batch_pass_after_cancellation",
    ) {
        return;
    }

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            empiroar_core::cancel::reset_cancel();
        }
    }
    let _reset = Reset;

    let make_batch = |position: u32| {
        RecordBatch::try_from_iter(vec![
            (
                "genetic_entity_id",
                Arc::new(StringArray::from(vec![format!("chr1:{position}:A:G")]))
                    as arrow::array::ArrayRef,
            ),
            (
                "position",
                Arc::new(UInt32Array::from(vec![position])) as arrow::array::ArrayRef,
            ),
            (
                "p_value",
                Arc::new(Float64Array::from(vec![1e-9])) as arrow::array::ArrayRef,
            ),
        ])
        .unwrap()
    };
    let batches = vec![
        Ok::<_, arrow::error::ArrowError>(make_batch(10)),
        Ok(make_batch(20)),
    ];
    let mut yielded = 0usize;
    let reader = batches.into_iter().inspect(|_| {
        yielded += 1;
        if yielded == 2 {
            empiroar_core::cancel::request_cancel();
        }
    });
    let file = MatchedFile {
        chrom: "chr1".to_string(),
        relative_path: "part.parquet".to_string(),
    };
    let candidates = read_local_batches(reader, &file, 5e-8)
        .expect("the active batch pass should finish after cancellation");

    assert_eq!(
        candidates
            .iter()
            .map(|candidate| candidate.position)
            .collect::<Vec<_>>(),
        vec![10, 20]
    );
}

// ------------------------------------------------------------------
// Read-path fixtures.
//
// A partitioned GWAS output whose row groups are overwhelmingly
// non-significant, which is the shape that makes row-group pruning worth
// measuring, plus test doubles that record what the read asked the store
// for. Request shape is the property under test: every correctness
// assertion below passes on a whole-object download too.
// ------------------------------------------------------------------

use std::ops::Range;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use arrow::array::{new_null_array, ArrayRef, BooleanArray, Float32Array};
use arrow::datatypes::{DataType, Field, Schema};
use bytes::Bytes;
use futures::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use object_store::throttle::{ThrottleConfig, ThrottledStore};
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    Result as ObjectStoreResult,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use tempfile::TempDir;

use empiroar_storage::LocalStorageBackend;

use crate::results_repo::{default_gwas_writer_props, gwas_physical_schema};

/// Rows per row group in the fixtures. Twenty groups per file is what makes
/// "only the admitted ones were fetched" a measurable claim rather than a
/// tautology; the group has to stay large enough that column-chunk bytes,
/// not per-chunk metadata, dominate the object, as they do in a real
/// genome-wide result file.
const FIXTURE_ROWS_PER_GROUP: usize = 500;
/// Row groups per fixture file.
const FIXTURE_ROW_GROUPS: usize = 20;
/// The p-value written for every non-significant row: far above any
/// threshold discovery runs with, so a row group's `p_value` minimum proves
/// the group cannot match.
const NULL_P_VALUE: f64 = 0.5;

/// Rows per row group parquet-rs writes when nothing overrides
/// `max_row_group_size` -- the regime the GWAS results writer actually runs
/// in, since `gwas_write_options` sets no override. Pinned against
/// `default_gwas_writer_props` in
/// [`production_geometry_prunes_whole_groups_not_parts_of_them`], so this
/// fixture cannot drift away from what production writes.
const PRODUCTION_ROWS_PER_GROUP: usize = 1_048_576;
/// Rows in the production-geometry fixture's chromosome that holds hits: one
/// full default row group plus a short second one. The smallest file at this
/// geometry that can show a group being skipped at all.
const PRODUCTION_SIGNAL_ROWS: usize = PRODUCTION_ROWS_PER_GROUP + 50_000;
/// Rows in the production-geometry fixture's hit-free chromosome: fewer than
/// one row group, which is the common case for a real chromosome file.
const PRODUCTION_NULL_ROWS: usize = 200_000;
/// Rows per `write` call in the production-geometry fixture. The row groups
/// are decided by `max_row_group_size`, not by this, which only bounds how
/// much of the fixture is materialised as Arrow arrays at once.
const PRODUCTION_BATCH_ROWS: usize = 100_000;

/// One fixture row: the three columns discovery reads.
#[derive(Clone, Debug)]
struct FixtureRow {
    variant_id: String,
    position: u32,
    p_value: f64,
}

/// Build a [`gwas_physical_schema`] batch from `rows`.
///
/// The full result schema is used rather than a three-column stand-in so the
/// projection saving being measured is the real one: discovery wants three of
/// the columns a GWAS result file actually holds.
fn results_batch(rows: &[FixtureRow]) -> RecordBatch {
    let schema = Arc::new(gwas_physical_schema());
    let n = rows.len();
    let columns: Vec<ArrayRef> = schema
        .fields()
        .iter()
        .map(|field| -> ArrayRef {
            match field.name().as_str() {
                "genetic_entity_id" => Arc::new(StringArray::from(
                    rows.iter()
                        .map(|r| r.variant_id.clone())
                        .collect::<Vec<_>>(),
                )),
                "position" => Arc::new(UInt32Array::from(
                    rows.iter().map(|r| r.position).collect::<Vec<_>>(),
                )),
                "p_value" => Arc::new(Float64Array::from(
                    rows.iter().map(|r| r.p_value).collect::<Vec<_>>(),
                )),
                _ if field.is_nullable() => new_null_array(field.data_type(), n),
                // Filler for the remaining non-nullable columns; their only
                // job is to make the file as wide as a real one.
                _ => match field.data_type() {
                    DataType::Utf8 => Arc::new(StringArray::from(vec!["linear"; n])),
                    DataType::UInt32 => Arc::new(UInt32Array::from(vec![0u32; n])),
                    DataType::Float32 => Arc::new(Float32Array::from(vec![0.0f32; n])),
                    DataType::Float64 => Arc::new(Float64Array::from(vec![0.0f64; n])),
                    DataType::Boolean => Arc::new(BooleanArray::from(vec![false; n])),
                    other => panic!("fixture does not fill {other:?}"),
                },
            }
        })
        .collect();
    RecordBatch::try_new(schema, columns).expect("fixture batch")
}

/// Write one fixture file with [`FIXTURE_ROWS_PER_GROUP`]-row row groups.
///
/// Statistics are left at parquet-rs' `Page` default, which is what
/// `default_gwas_writer_props` writes, because the row-group statistics
/// pruning reads are what this fixture exists to exercise. The fixture is
/// uncompressed where a real result file is ZSTD-3, so its column chunks are
/// larger relative to its footer than a real file's: the byte ratios below
/// are therefore conservative about the footer's share and optimistic about
/// nothing.
fn write_results_file(path: &Path, rows: &[FixtureRow]) {
    std::fs::create_dir_all(path.parent().expect("file has a parent")).expect("mkdir -p");
    let batch = results_batch(rows);
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(FIXTURE_ROWS_PER_GROUP))
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file = std::fs::File::create(path).expect("create fixture file");
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props)).expect("arrow writer");
    writer.write(&batch).expect("write fixture batch");
    writer.close().expect("close fixture writer");
}

/// Write one fixture file through the production writer configuration:
/// [`default_gwas_writer_props`] with no row-group override, so parquet-rs'
/// [`PRODUCTION_ROWS_PER_GROUP`] default decides the geometry, and ZSTD-3
/// plus the production encodings decide the chunk sizes.
///
/// Rows are written in [`PRODUCTION_BATCH_ROWS`] batches so a million-row
/// file never exists as Arrow arrays all at once; the row groups are the
/// writer's, not the batches'.
fn write_production_results_file(path: &Path, chrom: &str, rows: usize, hits: usize) {
    std::fs::create_dir_all(path.parent().expect("file has a parent")).expect("mkdir -p");
    let file = std::fs::File::create(path).expect("create fixture file");
    let mut writer = ArrowWriter::try_new(
        file,
        Arc::new(gwas_physical_schema()),
        Some(default_gwas_writer_props()),
    )
    .expect("arrow writer");
    let mut written = 0;
    while written < rows {
        let count = PRODUCTION_BATCH_ROWS.min(rows - written);
        let batch: Vec<FixtureRow> = (written..written + count)
            .map(|index| production_row(chrom, index, hits))
            .collect();
        writer.write(&results_batch(&batch)).expect("write batch");
        written += count;
    }
    writer.close().expect("close fixture writer");
}

/// One row of a production-geometry fixture file. The first `hits` rows of the
/// file are genome-wide significant, so every hit lands in row group 0 and any
/// later group is prunable.
fn production_row(chrom: &str, index: usize, hits: usize) -> FixtureRow {
    let position = 1_000_000 + (index as u32) * 100;
    FixtureRow {
        variant_id: format!("{chrom}:{position}:A:G"),
        position,
        p_value: if index < hits {
            1e-9 / (index as f64 + 1.0)
        } else {
            NULL_P_VALUE
        },
    }
}

/// Rows for one chromosome: [`FIXTURE_ROW_GROUPS`] row groups of
/// non-significant variants, with `significant_group` holding
/// `significant_count` genome-wide significant hits at its start.
fn chromosome_rows(
    chrom: &str,
    significant_group: usize,
    significant_count: usize,
) -> Vec<FixtureRow> {
    let mut rows = Vec::with_capacity(FIXTURE_ROW_GROUPS * FIXTURE_ROWS_PER_GROUP);
    for group in 0..FIXTURE_ROW_GROUPS {
        for offset in 0..FIXTURE_ROWS_PER_GROUP {
            let index = group * FIXTURE_ROWS_PER_GROUP + offset;
            let position = 1_000_000 + (index as u32) * 1_000;
            let significant = group == significant_group && offset < significant_count;
            rows.push(FixtureRow {
                variant_id: format!("{chrom}:{position}:A:G"),
                position,
                // Distinct p-values, so a locus lead is unambiguous.
                p_value: if significant {
                    1e-9 / (offset as f64 + 1.0)
                } else {
                    NULL_P_VALUE
                },
            });
        }
    }
    rows
}

const TARGET_SAMPLE_SET: &str = "SS1";
const TARGET_PHENOTYPE: &str = "P1";
/// `(chromosome, row group holding the hits, number of hits)`.
const TARGET_CHROMS: [(&str, usize, usize); 2] = [("1", 7, 3), ("2", 2, 2)];

/// A partitioned GWAS output on disk: the target `(SS1, P1)` on the given
/// chromosomes, plus decoy partitions for another sample set and another
/// phenotype that a full-root listing has to walk.
struct FixtureTree {
    _tmp: TempDir,
    root: String,
    chroms: Vec<String>,
}

impl FixtureTree {
    fn build() -> Self {
        Self::build_chroms(&TARGET_CHROMS)
    }

    /// The same partition layout at production row-group geometry: chromosome
    /// 1 holds three hits in its first row group and a second, hit-free
    /// group; chromosome 2 holds no hits at all. No decoys -- this fixture
    /// exists to measure bytes, and the listing behaviour is covered by the
    /// cheap fixtures.
    fn build_production() -> Self {
        let tmp = TempDir::new().expect("tempdir");
        let root = tmp.path().join("gwas_out");
        write_production_results_file(
            &root.join(Self::relative(TARGET_SAMPLE_SET, TARGET_PHENOTYPE, "1")),
            "1",
            PRODUCTION_SIGNAL_ROWS,
            3,
        );
        write_production_results_file(
            &root.join(Self::relative(TARGET_SAMPLE_SET, TARGET_PHENOTYPE, "2")),
            "2",
            PRODUCTION_NULL_ROWS,
            0,
        );
        Self {
            _tmp: tmp,
            root: root.to_string_lossy().to_string(),
            chroms: vec!["1".to_string(), "2".to_string()],
        }
    }

    fn build_chroms(specs: &[(&str, usize, usize)]) -> Self {
        let tmp = TempDir::new().expect("tempdir");
        let root = tmp.path().join("gwas_out");
        for (chrom, group, count) in specs {
            write_results_file(
                &root.join(Self::relative(TARGET_SAMPLE_SET, TARGET_PHENOTYPE, chrom)),
                &chromosome_rows(chrom, *group, *count),
            );
        }
        // Decoys: same shape, significant hits, wrong partition. A full-root
        // scan lists these; a narrow prefix never sees them.
        for (sample_set, phenotype) in [("SS2", TARGET_PHENOTYPE), (TARGET_SAMPLE_SET, "P2")] {
            for chrom in ["1", "2"] {
                write_results_file(
                    &root.join(Self::relative(sample_set, phenotype, chrom)),
                    &chromosome_rows(chrom, 0, 4),
                );
            }
        }
        Self {
            _tmp: tmp,
            root: root.to_string_lossy().to_string(),
            chroms: specs.iter().map(|(c, _, _)| c.to_string()).collect(),
        }
    }

    /// Also write the target's data under a *swapped* partition column order
    /// (`phenotype_id=.../sample_set_id=...`), so a prefix in the wrong order
    /// resolves to real objects.
    ///
    /// Without this, "a swapped prefix does not match the target's files"
    /// holds for the uninteresting reason that the path does not exist. These
    /// decoys hold significant hits, so a listing that reached them would
    /// change the discovered candidates, not just the file list.
    fn with_swapped_order_decoy(self) -> Self {
        for chrom in ["1", "2"] {
            write_results_file(
                &Path::new(&self.root).join(format!(
                    "phenotype_id={TARGET_PHENOTYPE}/sample_set_id={TARGET_SAMPLE_SET}/\
                     chrom={chrom}/part-0.parquet"
                )),
                &chromosome_rows(chrom, 0, 4),
            );
        }
        self
    }

    fn relative(sample_set: &str, phenotype: &str, chrom: &str) -> String {
        format!("sample_set_id={sample_set}/phenotype_id={phenotype}/chrom={chrom}/part-0.parquet")
    }

    /// Root-relative paths of the target's files, in discovery order.
    fn target_files(&self) -> Vec<String> {
        let mut files: Vec<String> = self
            .chroms
            .iter()
            .map(|chrom| Self::relative(TARGET_SAMPLE_SET, TARGET_PHENOTYPE, chrom))
            .collect();
        files.sort();
        files
    }

    fn matched(&self, target_chromosomes: &[String]) -> Vec<MatchedFile> {
        matched_partition_files(
            &self.root,
            &LocalStorageBackend::new(),
            TARGET_SAMPLE_SET,
            TARGET_PHENOTYPE,
            target_chromosomes,
        )
        .expect("matched files")
    }

    fn local_loader(&self) -> ParquetFileLoader {
        ParquetFileLoader::new_local(PathBuf::from(&self.root))
    }
}

/// What the old implementation did: list the whole output root and filter the
/// partition path client-side. Kept as the equivalence oracle for the narrow
/// listing.
fn full_root_scan(root: &str, sample_set_id: &str, phenotype_id: &str) -> Vec<String> {
    let storage = LocalStorageBackend::new();
    let mut matched: Vec<String> = storage
        .list_all_objects_with_prefix(root)
        .expect("list root")
        .into_iter()
        .filter(|relative| relative.ends_with(".parquet"))
        .filter(|relative| match parse_partition_path(relative) {
            Some(parsed) => {
                parsed.sample_set_id == sample_set_id && parsed.phenotype_id == phenotype_id
            }
            None => false,
        })
        .collect();
    matched.sort();
    matched
}

/// A whole-object, unpruned, unprojected local read: the shape discovery used
/// to take. The equivalence oracle for candidate content.
fn reference_candidates(
    loader: &ParquetFileLoader,
    files: &[MatchedFile],
    p_threshold: f64,
) -> Vec<LeadCandidate> {
    let mut out = Vec::new();
    for file in files {
        let reader = loader
            .open_builder(&file.relative_path)
            .expect("reference open_builder")
            .build()
            .expect("reference reader");
        for batch in reader {
            let batch = batch.expect("reference batch");
            append_significant_rows(
                &batch,
                &file.chrom,
                p_threshold,
                &file.relative_path,
                &mut out,
            )
            .expect("reference decode");
        }
    }
    out
}

/// "Strategy B" over an object store: download each whole object, serially,
/// then decode it. The remote discovery path is latency and byte baseline for
/// the ranged reader.
fn whole_object_candidates(
    store: &Arc<dyn ObjectStore>,
    files: &[MatchedFile],
    p_threshold: f64,
) -> Vec<LeadCandidate> {
    let mut out = Vec::new();
    for file in files {
        let path = ObjectPath::from(file.relative_path.as_str());
        let bytes: Bytes = test_object_store_runtime().block_on(async {
            store
                .get(&path)
                .await
                .expect("whole-object get")
                .bytes()
                .await
                .expect("whole-object bytes")
        });
        let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)
            .expect("whole-object footer")
            .build()
            .expect("whole-object reader");
        for batch in reader {
            let batch = batch.expect("whole-object batch");
            append_significant_rows(
                &batch,
                &file.chrom,
                p_threshold,
                &file.relative_path,
                &mut out,
            )
            .expect("whole-object decode");
        }
    }
    out
}

/// Comparable projection of a candidate list.
fn candidate_keys(candidates: &[LeadCandidate]) -> Vec<(String, String, u32, f64)> {
    candidates
        .iter()
        .map(|c| (c.variant_id.clone(), c.chrom.clone(), c.position, c.p_value))
        .collect()
}

/// Comparable projection of a locus list.
fn locus_keys(loci: &[LocusRegion]) -> Vec<(String, String, u32, u32, String, usize)> {
    loci.iter()
        .map(|l| {
            (
                l.locus_id.clone(),
                l.interval.chromosome.clone(),
                l.interval.start_pos,
                l.interval.end_pos,
                l.lead_variant.clone(),
                l.n_significant,
            )
        })
        .collect()
}

/// `StorageBackend` decorator that records every listing prefix asked for.
///
/// Everything else delegates to the local backend, so the recorded prefixes
/// are exactly what discovery asked the store for.
struct RecordingStorage {
    inner: LocalStorageBackend,
    prefixes: Mutex<Vec<String>>,
    listed_objects: Mutex<usize>,
}

impl RecordingStorage {
    fn new() -> Self {
        Self {
            inner: LocalStorageBackend::new(),
            prefixes: Mutex::new(Vec::new()),
            listed_objects: Mutex::new(0),
        }
    }

    fn prefixes(&self) -> Vec<String> {
        self.prefixes.lock().expect("prefix lock").clone()
    }

    fn listed_objects(&self) -> usize {
        *self.listed_objects.lock().expect("count lock")
    }
}

impl StorageBackend for RecordingStorage {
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
    fn list_all_objects_with_prefix(
        &self,
        prefix: &str,
    ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        self.prefixes
            .lock()
            .expect("prefix lock")
            .push(prefix.to_string());
        let listed = self.inner.list_all_objects_with_prefix(prefix)?;
        *self.listed_objects.lock().expect("count lock") += listed.len();
        Ok(listed)
    }
}

/// One `get_opts` call observed by [`RecordingObjectStore`].
///
/// Mirrors the same-named helper in `empiroar-genotype-io`'s
/// `genetic_entity_repo` tests.
#[derive(Clone, Debug)]
struct ObservedGet {
    path: String,
    requested: Option<GetRange>,
    served: Range<u64>,
}

impl ObservedGet {
    fn is_whole_object(&self) -> bool {
        self.requested.is_none()
    }

    fn bytes(&self) -> u64 {
        self.served.end - self.served.start
    }
}

/// `ObjectStore` decorator that records the byte range of every read.
///
/// Two quantities are recorded, because they are different costs and the
/// projection is only visible in one of them:
///
/// - **requested**: the ranges the parquet reader asked for, captured in
///   `get_ranges` before any merging. This is what the projection controls.
/// - **served**: the ranges the store actually answered, captured in
///   `get_opts`. `get_ranges` coalesces requests less than
///   `OBJECT_STORE_COALESCE_DEFAULT` (1 MiB) apart into one request spanning
///   the gap, so a read of three columns out of 31 can be *served* as one
///   range covering all 31 when the chunks are small. These are the bytes
///   that cross the network.
///
/// `get_ranges` is overridden rather than inherited so that the requested
/// side is observable at all; it still coalesces through `self`, so every
/// served range lands in `get_opts` exactly as the default would. A HEAD is
/// spelled as a rangeless `get_opts` with `head: true` and is deliberately
/// not recorded, or it would count as a whole-object download.
#[derive(Debug)]
struct RecordingObjectStore {
    inner: Arc<InMemory>,
    gets: Mutex<Vec<ObservedGet>>,
    requested_ranges: Mutex<Vec<(String, Range<u64>)>>,
}

impl RecordingObjectStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            gets: Mutex::new(Vec::new()),
            requested_ranges: Mutex::new(Vec::new()),
        })
    }

    fn observed_gets(&self) -> Vec<ObservedGet> {
        self.gets.lock().expect("recording lock").clone()
    }

    /// Bytes the reader asked `get_ranges` for, before coalescing.
    fn requested_range_bytes(&self) -> u64 {
        self.requested_ranges
            .lock()
            .expect("recording lock")
            .iter()
            .map(|(_, range)| range.end - range.start)
            .sum()
    }

    fn requested_range_count(&self) -> usize {
        self.requested_ranges.lock().expect("recording lock").len()
    }

    fn reset(&self) {
        self.gets.lock().expect("recording lock").clear();
        self.requested_ranges
            .lock()
            .expect("recording lock")
            .clear();
    }

    fn whole_object_gets(&self) -> usize {
        self.observed_gets()
            .iter()
            .filter(|get| get.is_whole_object())
            .count()
    }

    fn get_count(&self) -> usize {
        self.observed_gets().len()
    }

    fn bytes_fetched(&self) -> u64 {
        self.observed_gets().iter().map(ObservedGet::bytes).sum()
    }

    /// Paths in the order their *last* read completed.
    ///
    /// `get_opts` records after the inner store has answered, so this is
    /// completion order. It is what makes an out-of-order completion an
    /// assertable fact rather than a hope about scheduling.
    fn completion_order(&self) -> Vec<String> {
        let mut order: Vec<String> = Vec::new();
        for get in self.observed_gets() {
            order.retain(|path| path != &get.path);
            order.push(get.path);
        }
        order
    }
}

impl std::fmt::Display for RecordingObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecordingObjectStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for RecordingObjectStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: GetOptions,
    ) -> ObjectStoreResult<GetResult> {
        let requested = options.range.clone();
        let is_head = options.head;
        let result = self.inner.get_opts(location, options).await?;
        if !is_head {
            self.gets.lock().expect("recording lock").push(ObservedGet {
                path: location.to_string(),
                requested,
                served: result.range.clone(),
            });
        }
        Ok(result)
    }

    /// Records what was asked for, then coalesces through `self` exactly as
    /// the trait default does, so `get_opts` still sees every served range.
    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[Range<u64>],
    ) -> ObjectStoreResult<Vec<Bytes>> {
        {
            let mut requested = self.requested_ranges.lock().expect("recording lock");
            for range in ranges {
                requested.push((location.to_string(), range.clone()));
            }
        }
        object_store::coalesce_ranges(
            ranges,
            |range| self.get_range(location, range),
            object_store::OBJECT_STORE_COALESCE_DEFAULT,
        )
        .await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> ObjectStoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: CopyOptions,
    ) -> ObjectStoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// `ObjectStore` router that gives one file its own per-GET wait, so the read
/// submitted first can be the read that finishes last.
///
/// [`ThrottledStore`]'s wait is a property of the store, not of the path, so
/// per-file latency needs one throttled store per latency class and a router
/// in front. Both classes wrap the same backing store, so which one answers
/// a listing or a put is immaterial; only the read path is routed by path.
#[derive(Debug)]
struct SlowFileStore {
    slow: Arc<dyn ObjectStore>,
    fast: Arc<dyn ObjectStore>,
    slow_path: String,
}

impl SlowFileStore {
    fn new(inner: Arc<dyn ObjectStore>, slow_path: &str, latency: Duration) -> Arc<Self> {
        let throttled = |wait: Duration| -> Arc<dyn ObjectStore> {
            Arc::new(ThrottledStore::new(
                Arc::clone(&inner),
                ThrottleConfig {
                    wait_get_per_call: wait,
                    ..Default::default()
                },
            ))
        };
        Arc::new(Self {
            slow: throttled(latency),
            fast: throttled(Duration::ZERO),
            slow_path: slow_path.to_string(),
        })
    }

    fn route(&self, location: &ObjectPath) -> &Arc<dyn ObjectStore> {
        if location.as_ref() == self.slow_path {
            &self.slow
        } else {
            &self.fast
        }
    }
}

impl std::fmt::Display for SlowFileStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SlowFileStore({})", self.slow_path)
    }
}

#[async_trait::async_trait]
impl ObjectStore for SlowFileStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        self.fast.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        self.fast.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: GetOptions,
    ) -> ObjectStoreResult<GetResult> {
        self.route(location).get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[Range<u64>],
    ) -> ObjectStoreResult<Vec<Bytes>> {
        self.route(location).get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.fast.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.fast.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> ObjectStoreResult<ListResult> {
        self.fast.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: CopyOptions,
    ) -> ObjectStoreResult<()> {
        self.fast.copy_opts(from, to, options).await
    }
}

/// One row group of a fixture file, as the local copy's footer describes it.
struct RowGroupLayout {
    /// First byte of the group's first column chunk to the last byte of its
    /// last: the region a read of this group can legitimately touch.
    extent: Range<u64>,
    /// Summed length of just the [`DISCOVERY_PROJECTION_COLUMNS`] chunks in
    /// this group -- exactly what a projected read of it must request.
    projected_bytes: u64,
}

/// Row-group layout of a fixture file. Read from the local copy, so the
/// measurement itself costs no store traffic.
fn row_group_layout(path: &Path) -> Vec<RowGroupLayout> {
    let file = std::fs::File::open(path).expect("open fixture parquet");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("read parquet footer");
    builder
        .metadata()
        .row_groups()
        .iter()
        .map(|group| {
            let extent = group
                .columns()
                .iter()
                .map(|column| {
                    let (offset, length) = column.byte_range();
                    offset..offset + length
                })
                .reduce(|left, right| left.start.min(right.start)..left.end.max(right.end))
                .expect("row group has at least one column chunk");
            let projected_bytes = group
                .columns()
                .iter()
                .filter(|column| {
                    DISCOVERY_PROJECTION_COLUMNS.contains(&column.column_descr().name())
                })
                .map(|column| column.byte_range().1)
                .sum();
            RowGroupLayout {
                extent,
                projected_bytes,
            }
        })
        .collect()
}

/// One staged file and the layout of its row groups.
struct StagedFile {
    path: String,
    size: u64,
    row_groups: Vec<RowGroupLayout>,
}

/// The fixture tree staged in an in-memory object store behind a recording
/// decorator: the remote read path, under observation.
struct StagedTree {
    tree: FixtureTree,
    store: Arc<RecordingObjectStore>,
    files: Vec<StagedFile>,
}

impl StagedTree {
    fn build() -> Self {
        Self::from_tree(FixtureTree::build())
    }

    /// Stage the target's files only: they are what discovery reads, and the
    /// decoys' absence from the store proves the narrow listing is what
    /// selected them.
    fn from_tree(tree: FixtureTree) -> Self {
        let store = RecordingObjectStore::new();
        let mut files = Vec::new();
        for relative in tree.target_files() {
            let local = Path::new(&tree.root).join(&relative);
            let bytes = std::fs::read(&local).expect("read fixture bytes");
            files.push(StagedFile {
                path: relative.clone(),
                size: bytes.len() as u64,
                row_groups: row_group_layout(&local),
            });
            test_object_store_runtime()
                .block_on(store.put(
                    &ObjectPath::from(relative.as_str()),
                    Bytes::from(bytes).into(),
                ))
                .expect("stage fixture object");
        }
        store.reset();
        Self { tree, store, files }
    }

    fn object_bytes(&self) -> u64 {
        self.files.iter().map(|file| file.size).sum()
    }

    fn row_group_count(&self) -> usize {
        self.files.iter().map(|file| file.row_groups.len()).sum()
    }

    /// Built through [`CandidateSource::remote`], the same constructor the
    /// production path uses, so the profiler wrap is on the measured path.
    fn source(&self) -> CandidateSource {
        CandidateSource::remote(Arc::clone(&self.store) as Arc<dyn ObjectStore>)
    }

    /// The recorded store behind a per-GET wait, for latency measurement.
    fn throttled_store(&self, latency: Duration) -> Arc<dyn ObjectStore> {
        Arc::new(ThrottledStore::new(
            Arc::clone(&self.store) as Arc<dyn ObjectStore>,
            ThrottleConfig {
                wait_get_per_call: latency,
                ..Default::default()
            },
        ))
    }

    /// Bytes fetched that landed inside some row group's column-chunk extent:
    /// the payload the read actually wanted.
    ///
    /// Kept apart from the footer because the two answer different questions.
    /// Column-chunk bytes measure whether pruning and projection work; footer
    /// bytes are fixed per-file overhead, which a 20-row-group fixture
    /// exaggerates and a genome-wide file amortises. One combined ratio would
    /// conflate them and could hide a regression in either.
    fn column_chunk_bytes(&self) -> u64 {
        let mut total = 0;
        for get in self.store.observed_gets() {
            for file in &self.files {
                if get.path != file.path {
                    continue;
                }
                for group in &file.row_groups {
                    let start = get.served.start.max(group.extent.start);
                    let end = get.served.end.min(group.extent.end);
                    total += end.saturating_sub(start);
                }
            }
        }
        total
    }

    /// Bytes a projected read of exactly `groups` must request: the figure
    /// [`RecordingObjectStore::requested_range_bytes`] is compared against.
    ///
    /// `groups` is `(file, row group index)` pairs, the same shape
    /// [`Self::touched_row_groups`] returns, so an expectation can be written
    /// once and used for both the "which groups" and the "how many bytes"
    /// assertion.
    fn projected_bytes_of(&self, groups: &[(String, usize)]) -> u64 {
        groups
            .iter()
            .map(|(path, index)| {
                let file = self
                    .files
                    .iter()
                    .find(|file| file.path == *path)
                    .unwrap_or_else(|| panic!("no staged file '{path}'"));
                file.row_groups[*index].projected_bytes
            })
            .sum()
    }

    /// Every `(file, row group index)` pair in the staged tree, sorted.
    fn all_row_groups(&self) -> Vec<(String, usize)> {
        let mut all: Vec<(String, usize)> = self
            .files
            .iter()
            .flat_map(|file| {
                (0..file.row_groups.len()).map(move |index| (file.path.clone(), index))
            })
            .collect();
        all.sort();
        all
    }

    /// Bytes fetched outside every column-chunk extent: the footer, plus the
    /// magic tail and any page index stored beside it.
    fn footer_bytes(&self) -> u64 {
        self.store.bytes_fetched() - self.column_chunk_bytes()
    }

    /// Reads that touched a file's trailing metadata region, per file. Two is
    /// what one footer read costs (the tail, then the metadata it points at);
    /// more than that means the footer was fetched again.
    fn footer_reads_per_file(&self) -> Vec<(String, usize)> {
        let gets = self.store.observed_gets();
        self.files
            .iter()
            .map(|file| {
                let last_chunk_end = file
                    .row_groups
                    .iter()
                    .map(|group| group.extent.end)
                    .max()
                    .expect("fixture file has row groups");
                let count = gets
                    .iter()
                    .filter(|get| get.path == file.path && get.served.end > last_chunk_end)
                    .count();
                (file.path.clone(), count)
            })
            .collect()
    }

    /// `(file, row group)` pairs whose column-chunk extent a read overlapped.
    fn touched_row_groups(&self) -> Vec<(String, usize)> {
        let gets = self.store.observed_gets();
        let mut touched = Vec::new();
        for file in &self.files {
            for (index, group) in file.row_groups.iter().enumerate() {
                let overlapped = gets.iter().any(|get| {
                    get.path == file.path
                        && get.served.start < group.extent.end
                        && group.extent.start < get.served.end
                });
                if overlapped {
                    touched.push((file.path.clone(), index));
                }
            }
        }
        touched
    }
}

/// The row groups the fixture's hits live in, as [`StagedTree::touched_row_groups`]
/// reports them.
fn expected_hit_row_groups() -> Vec<(String, usize)> {
    let mut expected: Vec<(String, usize)> = TARGET_CHROMS
        .iter()
        .map(|(chrom, group, _)| {
            (
                FixtureTree::relative(TARGET_SAMPLE_SET, TARGET_PHENOTYPE, chrom),
                *group,
            )
        })
        .collect();
    expected.sort();
    expected
}

#[test]
fn discovery_lists_only_the_target_partition_prefix() {
    // Defect (a): the old implementation listed the whole output root and
    // filtered client-side, so a tree holding many sample sets and phenotypes
    // paid to list all of them.
    let tree = FixtureTree::build();
    let storage = RecordingStorage::new();
    let matched = matched_partition_files(
        &tree.root,
        &storage,
        TARGET_SAMPLE_SET,
        TARGET_PHENOTYPE,
        &[],
    )
    .expect("matched files");

    assert_eq!(
        storage.prefixes(),
        vec![format!(
            "{}/sample_set_id={TARGET_SAMPLE_SET}/phenotype_id={TARGET_PHENOTYPE}",
            tree.root
        )],
        "exactly one LIST, and it is the target's partition prefix"
    );
    let root_objects = LocalStorageBackend::new()
        .list_all_objects_with_prefix(&tree.root)
        .expect("list root")
        .len();
    assert_eq!(matched.len(), TARGET_CHROMS.len());
    assert!(
        storage.listed_objects() < root_objects,
        "narrow prefix listed {} objects; the root holds {root_objects}",
        storage.listed_objects()
    );
    println!(
        "LIST: 1 request, {} objects listed (full-root scan: {root_objects} objects)",
        storage.listed_objects()
    );
}

#[test]
fn partition_prefix_follows_writer_column_order() {
    // The gotcha this pins: a prefix whose partition columns are in any other
    // order matches zero objects, and the only symptom is "no GWAS Parquet
    // files found" -- which reads as missing data, not as a bad prefix.
    assert_eq!(
        partition_columns::gwas_partition_column_names()[..2],
        ["sample_set_id", "phenotype_id"],
        "the prefix is built from these, in this order"
    );
    assert_eq!(
        target_partition_prefix(TARGET_SAMPLE_SET, TARGET_PHENOTYPE).expect("prefix"),
        "sample_set_id=SS1/phenotype_id=P1"
    );

    // Asserted against a tree that really holds both layouts, so "the
    // swapped prefix is not what discovery reads" is not just "that path
    // does not exist".
    let tree = FixtureTree::build().with_swapped_order_decoy();
    let storage = LocalStorageBackend::new();
    let swapped = format!(
        "{}/phenotype_id={TARGET_PHENOTYPE}/sample_set_id={TARGET_SAMPLE_SET}",
        tree.root
    );
    let listed = storage
        .list_all_objects_with_prefix(&swapped)
        .expect("list the swapped-order prefix");
    assert_eq!(
        listed.len(),
        2,
        "the swapped-order path must hold objects for this test to mean anything: {listed:?}"
    );

    let matched: Vec<String> = tree
        .matched(&[])
        .into_iter()
        .map(|file| file.relative_path)
        .collect();
    assert_eq!(
        matched,
        tree.target_files(),
        "discovery reads the writer-order partition, not the swapped-order one"
    );
    assert!(
        matched
            .iter()
            .all(|path| path.starts_with("sample_set_id=")),
        "a matched path must begin with the first writer partition column: {matched:?}"
    );
}

/// An empty parquet file with `fields`, read back far enough to expose its
/// [`SchemaDescriptor`]. Written rather than hand-built, because leaf order
/// is the writer's product and a hand-built descriptor could assert an order
/// parquet never emits.
fn parquet_schema_fixture(fields: Vec<Field>) -> ParquetRecordBatchReaderBuilder<Bytes> {
    let schema = Arc::new(Schema::new(fields));
    let columns: Vec<ArrayRef> = schema
        .fields()
        .iter()
        .map(|field| arrow::array::new_empty_array(field.data_type()))
        .collect();
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("empty batch");
    let mut buffer: Vec<u8> = Vec::new();
    let mut writer =
        ArrowWriter::try_new(&mut buffer, Arc::clone(&schema), None).expect("arrow writer");
    writer.write(&batch).expect("write empty batch");
    writer.close().expect("close writer");
    ParquetRecordBatchReaderBuilder::try_new(Bytes::from(buffer)).expect("read footer")
}

#[test]
fn discovery_leaves_resolve_by_name_not_by_file_position() {
    // The leaves are *file* leaf indices, which is what
    // `RowGroupMetaData::column` is indexed by and what
    // `ProjectionMask::leaves` takes. Asserted over a schema that puts the
    // discovery columns in a different order from
    // DISCOVERY_PROJECTION_COLUMNS and behind filler columns, so a resolution
    // that assumed the file's order -- or that the discovery columns come
    // first, as they do in the real schema -- picks the wrong column.
    let builder = parquet_schema_fixture(vec![
        Field::new("filler_a", DataType::Float64, false),
        Field::new("p_value", DataType::Float64, false),
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("filler_b", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
    ]);
    let leaves =
        DiscoveryLeaves::resolve(builder.parquet_schema(), "fixture.parquet").expect("resolve");
    assert_eq!(
        leaves.projected,
        vec![2, 4, 1],
        "projected leaves are the file's indices for genetic_entity_id, position, p_value"
    );
    assert_eq!(
        leaves.p_value, 1,
        "the pruning leaf is p_value's own file index"
    );

    // A file missing discovery columns fails naming all of them, rather than
    // pruning on whichever leaf happened to be in that position.
    let short =
        parquet_schema_fixture(vec![Field::new("genetic_entity_id", DataType::Utf8, false)]);
    let err = match DiscoveryLeaves::resolve(short.parquet_schema(), "short.parquet") {
        Err(err) => err,
        Ok(_) => panic!("a file missing discovery columns must not resolve"),
    };
    assert!(
        err.contains("short.parquet")
            && err.contains("position")
            && err.contains("p_value")
            && err.contains("--output-schema"),
        "error must name the file, every missing column, and --output-schema: {err}"
    );
}

#[test]
fn candidate_source_open_dispatches_on_the_root_scheme() {
    // The remote arm is the one this change added, and nothing else in this
    // module's tests reaches it: every other remote test injects a store
    // directly so the reads can be observed. Construction is asserted here
    // instead -- a remote root must not fall through to the local reader,
    // which would read bucket paths off the local filesystem and report them
    // as missing files.
    assert!(
        matches!(
            CandidateSource::open("s3://bucket/gwas_out").expect("remote root"),
            CandidateSource::Remote(_)
        ),
        "an s3:// root must open the remote arm"
    );
    assert!(
        matches!(
            CandidateSource::open("gs://bucket/gwas_out").expect("remote root"),
            CandidateSource::Remote(_)
        ),
        "a gs:// root must open the remote arm"
    );
    assert!(
        matches!(
            CandidateSource::open("/tmp/gwas_out").expect("local root"),
            CandidateSource::Local(_)
        ),
        "a filesystem path must open the local arm"
    );
    // A remote scheme with nothing to name a bucket is an error, not a
    // silent local read.
    let err = match CandidateSource::open("s3://") {
        Err(err) => err,
        Ok(_) => panic!("a bucketless s3 root must not open a source"),
    };
    assert!(
        err.to_string().contains("object store for 's3://'"),
        "the error must name the root it failed on: {err}"
    );
}

#[test]
fn a_partition_value_that_cannot_be_written_is_rejected_before_listing() {
    // The listing prefix is built with `build_partition_segment`, the same
    // function the writer uses for the path segments, so a value that could
    // never appear on disk fails by name instead of listing nothing and
    // reporting "no GWAS Parquet files found" -- which reads as missing data.
    // The config boundary rejects the same set earlier
    // (`run.rs::validate_resolved_partition_values`); this covers the
    // discovery entry point directly, which is reachable as a library call.
    let tree = FixtureTree::build();
    let storage = LocalStorageBackend::new();
    for (sample_set, phenotype, expected) in [
        ("", TARGET_PHENOTYPE, "must not be empty"),
        (TARGET_SAMPLE_SET, "", "must not be empty"),
        ("SS 1", TARGET_PHENOTYPE, "disallowed character"),
        (TARGET_SAMPLE_SET, "P/2", "disallowed character"),
        (
            partition_encoding::HIVE_DEFAULT_PARTITION,
            TARGET_PHENOTYPE,
            "reserved as the null sentinel",
        ),
    ] {
        let err = matched_partition_files(&tree.root, &storage, sample_set, phenotype, &[])
            .expect_err("an unwritable partition value must be rejected");
        let message = err.to_string();
        assert!(
            message.contains("cannot build a discovery listing prefix"),
            "({sample_set:?}, {phenotype:?}) failed for the wrong reason: {message}"
        );
        assert!(
            message.contains(expected),
            "({sample_set:?}, {phenotype:?}) message should say {expected:?}: {message}"
        );
        assert!(
            !message.contains("no GWAS Parquet files found"),
            "an invalid value must not be reported as missing data: {message}"
        );
    }
    // The null sentinel is rejected as a *concrete* value only; a normal
    // value that merely contains allowed punctuation still works.
    assert!(matched_partition_files(
        &tree.root,
        &storage,
        TARGET_SAMPLE_SET,
        TARGET_PHENOTYPE,
        &[]
    )
    .is_ok());
}

#[test]
fn narrow_listing_selects_the_same_files_as_a_full_root_scan() {
    let tree = FixtureTree::build();
    let matched: Vec<String> = tree
        .matched(&[])
        .into_iter()
        .map(|file| file.relative_path)
        .collect();
    assert_eq!(
        matched,
        full_root_scan(&tree.root, TARGET_SAMPLE_SET, TARGET_PHENOTYPE),
        "the narrow LIST selects exactly what the old full-root scan did"
    );
}

const CANONICAL_CHROMS: [(&str, usize, usize); 3] =
    [("chr1", 7, 3), ("chr2", 2, 2), ("chr21", 1, 2)];

fn matched_chroms(tree: &FixtureTree, request: &[&str]) -> Result<Vec<String>, String> {
    let request: Vec<String> = request.iter().map(|value| value.to_string()).collect();
    matched_partition_files(
        &tree.root,
        &LocalStorageBackend::new(),
        TARGET_SAMPLE_SET,
        TARGET_PHENOTYPE,
        &request,
    )
    .map(|files| files.into_iter().map(|file| file.chrom).collect())
    .map_err(|err| err.to_string())
}

#[test]
fn chromosome_filter_selects_the_requested_subset() {
    let tree = FixtureTree::build_chroms(&CANONICAL_CHROMS);
    assert_eq!(matched_chroms(&tree, &["chr2"]), Ok(vec!["chr2".into()]));
}

#[test]
fn bare_and_prefixed_request_tokens_select_the_canonical_partitions() {
    let tree = FixtureTree::build_chroms(&CANONICAL_CHROMS);
    assert_eq!(matched_chroms(&tree, &["21"]), Ok(vec!["chr21".into()]));
    assert_eq!(
        matched_chroms(&tree, &["chr1", "21"]),
        Ok(vec!["chr1".into(), "chr21".into()])
    );
}

/// A named chromosome with no partition is an error even when others
/// match, rather than a smaller discovery than was asked for.
#[test]
fn absent_named_chromosome_is_refused_even_when_others_match() {
    let tree = FixtureTree::build_chroms(&CANONICAL_CHROMS);
    let err = matched_chroms(&tree, &["chr1", "chr22"]).expect_err("chr22 has no partition");
    assert_eq!(
        err,
        "--target-chromosomes: 'chr22' is not in the dataset. Dataset chromosomes: chr1, chr2, chr21."
    );
}

/// Partitions spelled `1` would be skipped by an exact `chr1` match.
#[test]
fn alias_partition_of_a_named_chromosome_is_refused() {
    let tree = FixtureTree::build();
    let err = matched_chroms(&tree, &["chr1"]).expect_err("partition 1 is an alias of chr1");
    assert!(err.contains("not canonical: 1."), "{err}");
}

#[test]
fn remote_read_fetches_only_admitted_row_groups() {
    // Defect (b): the old remote read downloaded the whole object, so a
    // projection or a row-group selection saved decode CPU and zero bytes.
    let staged = StagedTree::build();
    let files = staged.tree.matched(&[]);
    let candidates = staged
        .source()
        .read_candidates(&files, 5e-8)
        .expect("remote read");

    assert_eq!(
        candidate_keys(&candidates),
        candidate_keys(&reference_candidates(
            &staged.tree.local_loader(),
            &files,
            5e-8
        )),
        "pruned remote read returns exactly the whole-object read's candidates"
    );
    assert_eq!(
        staged.touched_row_groups(),
        expected_hit_row_groups(),
        "only the row groups whose p_value minimum could match were fetched"
    );
    assert_eq!(
        staged.store.whole_object_gets(),
        0,
        "no unbounded whole-object GET on the remote path"
    );
    // Two reads is one footer: the 8-byte tail that carries the metadata
    // length, then a suffix of that length. Anything more means a second
    // builder re-fetched metadata the first one already had, which on a
    // heavily pruned read can cost more than the download it replaced.
    for (path, reads) in staged.footer_reads_per_file() {
        assert!(
            reads <= 2,
            "footer of '{path}' read {reads} times in one discovery pass"
        );
    }
    println!(
        "footer reads per file: {:?}",
        staged.footer_reads_per_file()
    );
    let object_bytes = staged.object_bytes();
    let chunk_bytes = staged.column_chunk_bytes();
    let footer_bytes = staged.footer_bytes();
    // What the reader asked for is exactly the projected columns of the
    // admitted groups -- an equality, not a bound, so a projection or pruning
    // that widened by one column chunk fails here.
    assert_eq!(
        staged.store.requested_range_bytes(),
        staged.projected_bytes_of(&expected_hit_row_groups()),
        "requested bytes must be exactly the projected chunks of the admitted groups"
    );
    assert!(
        chunk_bytes * 20 < object_bytes,
        "column-chunk bytes {chunk_bytes} are not a small fraction of {object_bytes}"
    );
    println!(
        "pruned read: {} column-chunk bytes requested, {} served (+{} footer bytes) = {} of \
         {} object bytes ({:.1}%), {} GETs, {}/{} row groups touched",
        staged.store.requested_range_bytes(),
        chunk_bytes,
        footer_bytes,
        chunk_bytes + footer_bytes,
        object_bytes,
        100.0 * (chunk_bytes + footer_bytes) as f64 / object_bytes as f64,
        staged.store.get_count(),
        staged.touched_row_groups().len(),
        staged.row_group_count()
    );
}

#[test]
fn remote_read_fetches_no_column_chunks_when_no_row_group_can_match() {
    // A threshold below every p-value in the file: the footer statistics
    // answer the whole question, so the read must stop there.
    let staged = StagedTree::build();
    let files = staged.tree.matched(&[]);
    let candidates = staged
        .source()
        .read_candidates(&files, 1e-30)
        .expect("remote read");
    assert!(candidates.is_empty());
    assert_eq!(
        staged.store.requested_range_count(),
        0,
        "a fully pruned read asks for no column chunk at all"
    );
    assert_eq!(
        staged.column_chunk_bytes(),
        0,
        "a fully pruned read fetches no column chunk bytes"
    );
    assert_eq!(staged.touched_row_groups(), Vec::<(String, usize)>::new());
    assert_eq!(staged.store.whole_object_gets(), 0);
    assert!(staged.footer_bytes() > 0, "the footer still had to be read");
    for (path, reads) in staged.footer_reads_per_file() {
        assert!(
            reads <= 2,
            "footer of '{path}' read {reads} times in a fully pruned pass"
        );
    }
    println!(
        "fully pruned read: 0 column-chunk bytes + {} footer bytes of {} object bytes",
        staged.footer_bytes(),
        staged.object_bytes()
    );
}

/// The regime the other byte tests do *not* measure.
///
/// Those fixtures use 500-row row groups, which makes pruning look far
/// better than production: 40 groups over two files give the statistics a
/// fine grain to cut on. The GWAS results writer sets no
/// `max_row_group_size`, so a real result file is written in
/// [`PRODUCTION_ROWS_PER_GROUP`]-row groups -- ~2,000x coarser. At that
/// grain pruning is all-or-nothing per group: a group containing one hit is
/// read in full.
///
/// Measured here (ZSTD-3, production encodings, 1,098,576 rows on chr1 with
/// three hits in row group 0 and 200,000 hit-free rows on chr2):
///
/// - staged objects: 658,925 bytes
/// - requested column-chunk bytes: 425,484 (64.6% of the objects)
/// - served over the wire including footers: 440,172 bytes
/// - what pruning removed: chr1's second row group and the whole of chr2
///
/// So the honest production figure is 1.5x fewer bytes than a whole-object
/// read of the same tree, not the 20.0x the 500-row fixture shows (472,328
/// -> 23,562 requested bytes). What survives at production geometry is the
/// projection, the skipped hit-free *files*, and the concurrency -- not
/// fine-grained row-group selection.
#[test]
fn production_geometry_prunes_whole_groups_not_parts_of_them() {
    // The premise: nothing in the GWAS write path narrows the row group, so
    // the parquet default is the production geometry. If a caller ever sets
    // `max_row_group_size`, this fails and the numbers above are restated.
    assert_eq!(
        default_gwas_writer_props().max_row_group_row_count(),
        Some(PRODUCTION_ROWS_PER_GROUP),
        "GWAS results are written at the parquet default row-group size"
    );

    let staged = StagedTree::from_tree(FixtureTree::build_production());
    assert_eq!(
        staged
            .files
            .iter()
            .map(|f| f.row_groups.len())
            .collect::<Vec<_>>(),
        vec![2, 1],
        "chr1 must span two default-sized row groups and chr2 less than one"
    );

    let files = staged.tree.matched(&[]);
    let candidates = staged
        .source()
        .read_candidates(&files, 5e-8)
        .expect("remote read");
    assert_eq!(
        candidate_keys(&candidates),
        candidate_keys(&reference_candidates(
            &staged.tree.local_loader(),
            &files,
            5e-8
        )),
        "production-geometry read returns the same candidates as a full read"
    );

    // All-or-nothing: the one group holding hits is read, its sibling and the
    // hit-free file are not.
    let admitted = vec![(staged.tree.target_files()[0].clone(), 0usize)];
    assert_eq!(
        staged.touched_row_groups(),
        admitted,
        "only the row group holding the hits was fetched"
    );
    assert_eq!(staged.store.whole_object_gets(), 0);
    let requested = staged.store.requested_range_bytes();
    assert_eq!(
        requested,
        staged.projected_bytes_of(&admitted),
        "requested bytes are exactly the projected chunks of the admitted group"
    );
    // The claim this test exists to keep honest: at production geometry the
    // admitted group alone is the majority of the tree's bytes. A margin, not
    // an equality, because ZSTD output size is not a stable number to pin:
    // half is the boundary between "pruning is the win" and "it is not".
    assert!(
        requested * 2 > staged.object_bytes(),
        "expected the admitted group to dominate; requested {requested} of {}",
        staged.object_bytes()
    );
    println!(
        "production geometry: {requested} column-chunk bytes requested, {} served \
         (+{} footer bytes) of {} object bytes ({:.1}% requested), {} GETs, {}/{} row groups \
         touched, {} rows",
        staged.column_chunk_bytes(),
        staged.footer_bytes(),
        staged.object_bytes(),
        100.0 * requested as f64 / staged.object_bytes() as f64,
        staged.store.get_count(),
        staged.touched_row_groups().len(),
        staged.row_group_count(),
        PRODUCTION_SIGNAL_ROWS + PRODUCTION_NULL_ROWS,
    );
}

#[test]
fn permissive_threshold_requests_only_projected_columns_of_every_row_group() {
    // The other end of the range: nothing can be pruned, so the only saving
    // left is the projection -- 3 of the file's columns, which is worth
    // far less than that ratio suggests. The three projected columns carry
    // per-variant values while most of the rest are constant or null per
    // file and compress to almost nothing.
    let staged = StagedTree::build();
    let files = staged.tree.matched(&[]);
    let candidates = staged
        .source()
        .read_candidates(&files, 1.0)
        .expect("remote read");
    assert_eq!(
        candidate_keys(&candidates),
        candidate_keys(&reference_candidates(
            &staged.tree.local_loader(),
            &files,
            1.0
        )),
        "an all-admitting threshold returns the whole file's rows"
    );
    assert_eq!(
        staged.touched_row_groups().len(),
        staged.row_group_count(),
        "nothing was pruned"
    );
    assert_eq!(staged.store.whole_object_gets(), 0);
    // The projection's own effect, as an equality: the reader must ask for
    // the projected column chunks of every row group and nothing else.
    let projected = staged.projected_bytes_of(&staged.all_row_groups());
    assert_eq!(
        staged.store.requested_range_bytes(),
        projected,
        "requested bytes must be exactly the projected chunks of every group"
    );
    // `effect_allele` and `other_allele` sit between `position` and
    // `p_value`, so the three projected leaves are no longer a contiguous
    // 0..2 span. Coalescing may swallow the allele chunks that lie between
    // them. The requested figure stays the projected chunks; served may be
    // larger by exactly those in-between chunks. The footer is the only
    // other bytes served but never requested.
    let served = staged.store.bytes_fetched();
    assert!(
        staged.column_chunk_bytes() >= projected,
        "served column chunks cannot be smaller than the projected ones"
    );
    println!(
        "unpruned read: {projected} column-chunk bytes requested, {} served (+{} footer \
         bytes) = {served} of {} object bytes ({:.1}%)",
        staged.column_chunk_bytes(),
        staged.footer_bytes(),
        staged.object_bytes(),
        100.0 * served as f64 / staged.object_bytes() as f64
    );
    println!(
        "  projected chunks are {:.1}% of the staged objects",
        100.0 * projected as f64 / staged.object_bytes() as f64
    );
}

#[test]
fn remote_candidate_order_survives_reads_completing_out_of_order() {
    // Defect (c): `buffer_unordered` yields in completion order, so without
    // the reassembly by submission index the candidate list would reshuffle
    // with the network's timing. Over an in-memory store every read completes
    // in submission order and the reassembly is untested, so the first file
    // submitted is given a per-GET wait no other file has: it is therefore
    // the last to finish, and a completion-order collection would put its
    // candidates last instead of first.
    const SLOW_GET: Duration = Duration::from_millis(40);
    /// Four files, so "first submitted, last completed" is a real
    /// rearrangement rather than a swap of two.
    const DETERMINISM_CHROMS: [(&str, usize, usize); 4] =
        [("1", 7, 3), ("2", 2, 2), ("3", 11, 1), ("4", 0, 2)];

    let staged = StagedTree::from_tree(FixtureTree::build_chroms(&DETERMINISM_CHROMS));
    let files = staged.tree.matched(&[]);
    assert_eq!(files.len(), DETERMINISM_CHROMS.len());
    assert!(
        DISCOVERY_FILE_CONCURRENCY >= files.len(),
        "every file must be in flight at once for the slow one to finish last"
    );
    let slowest = files[0].relative_path.clone();
    let slow_store: Arc<dyn ObjectStore> = SlowFileStore::new(
        Arc::clone(&staged.store) as Arc<dyn ObjectStore>,
        &slowest,
        SLOW_GET,
    );

    let candidates = CandidateSource::remote(Arc::clone(&slow_store))
        .read_candidates(&files, 5e-8)
        .expect("remote read");

    // The premise of the test, asserted rather than assumed: the file
    // submitted first was the last one the store finished answering.
    let completion = staged.store.completion_order();
    assert_eq!(
        completion.last().map(String::as_str),
        Some(slowest.as_str()),
        "expected '{slowest}' to complete last; completion order was {completion:?}"
    );

    // Reassembly by submission index: the candidates are in file order, which
    // is the sorted listing order, not the order the reads came back in.
    assert_eq!(
        candidate_keys(&candidates),
        candidate_keys(&reference_candidates(
            &staged.tree.local_loader(),
            &files,
            5e-8
        )),
        "candidate order must follow submission order, not completion order"
    );
    let chroms: Vec<String> = candidates.iter().map(|c| c.chrom.clone()).collect();
    let mut sorted = chroms.clone();
    sorted.sort();
    assert_eq!(chroms, sorted, "candidates follow the sorted file order");
    // Repeating it must not change the answer either.
    staged.store.reset();
    let again = CandidateSource::remote(slow_store)
        .read_candidates(&files, 5e-8)
        .expect("remote read");
    assert_eq!(candidate_keys(&again), candidate_keys(&candidates));
}

#[test]
fn loci_are_invariant_under_candidate_order() {
    // The weaker, true claim about ordering: the loci do not depend on the
    // candidate order at all, because `discover_from_candidates` groups
    // through a `BTreeMap` and orders within a chromosome by the total
    // `(p_value, position, variant_id)` key. Reversing the candidate list --
    // the most extreme reordering a completion-order bug could produce --
    // must not move a locus boundary or a lead variant.
    let staged = StagedTree::build();
    let files = staged.tree.matched(&[]);
    let candidates = staged
        .source()
        .read_candidates(&files, 5e-8)
        .expect("remote read");
    assert!(
        candidates.len() > 1,
        "reversing a list of one proves nothing"
    );
    let mut reversed = candidates.clone();
    reversed.reverse();
    assert_ne!(
        candidate_keys(&reversed),
        candidate_keys(&candidates),
        "the reversal must actually change the input order"
    );
    for strategy in [LocusStrategy::FixedMerge, LocusStrategy::Adaptive] {
        let discovery_params = discovery_params(strategy, 500_000);
        assert_eq!(
            locus_keys(&discover_from_candidates(
                reversed.clone(),
                &discovery_params
            )),
            locus_keys(&discover_from_candidates(
                candidates.clone(),
                &discovery_params
            )),
            "loci must not depend on candidate order ({strategy:?})"
        );
    }
}

#[test]
fn pruned_reads_match_whole_object_reads_for_every_threshold() {
    // Equivalence across both paths and the full threshold range: nothing
    // admitted, the real genome-wide threshold, everything admitted.
    let staged = StagedTree::build();
    let files = staged.tree.matched(&[]);
    let loader = staged.tree.local_loader();
    let discovery_params = discovery_params(LocusStrategy::FixedMerge, 500_000);
    for threshold in [1e-30, 5e-8, 1.0] {
        let reference = reference_candidates(&loader, &files, threshold);
        let local = CandidateSource::Local(staged.tree.local_loader())
            .read_candidates(&files, threshold)
            .expect("local read");
        let remote = staged
            .source()
            .read_candidates(&files, threshold)
            .expect("remote read");
        assert_eq!(
            candidate_keys(&local),
            candidate_keys(&reference),
            "local pruned read differs at p <= {threshold}"
        );
        assert_eq!(
            candidate_keys(&remote),
            candidate_keys(&reference),
            "remote pruned read differs at p <= {threshold}"
        );
        assert_eq!(
            locus_keys(&discover_from_candidates(remote, &discovery_params)),
            locus_keys(&discover_from_candidates(reference, &discovery_params)),
            "loci differ at p <= {threshold}"
        );
    }
    // Multiple chromosomes reach the loci, and the end-to-end entry point
    // agrees with the oracle.
    let mut params_at_threshold = discovery_params.clone();
    params_at_threshold.locus_p_threshold = 5e-8;
    let loci = discover_loci(
        &staged.tree.root,
        &LocalStorageBackend::new(),
        TARGET_SAMPLE_SET,
        TARGET_PHENOTYPE,
        &[],
        &params_at_threshold,
    )
    .expect("discover_loci");
    assert_eq!(
        locus_keys(&loci),
        locus_keys(&discover_from_candidates(
            reference_candidates(&loader, &files, 5e-8),
            &params_at_threshold
        ))
    );
    let chroms: std::collections::BTreeSet<&str> = loci
        .iter()
        .map(|l| l.interval.chromosome.as_str())
        .collect();
    assert_eq!(
        chroms.len(),
        TARGET_CHROMS.len(),
        "both chromosomes discovered"
    );
}

#[test]
fn pruned_parallel_reads_beat_serial_whole_object_reads_under_get_latency() {
    // Bytes are only half the cost; the other half is round trips. The old
    // path downloaded each object whole, one file after another, so its
    // latency grew with the file count. This measures both arms over an
    // in-memory store wrapped in a per-GET wait, the same harness
    // `genetic_entity_repo`'s latency tests use.
    const GET_LATENCY: Duration = Duration::from_millis(20);
    /// Chromosomes staged for this arm: enough files that "serial" and
    /// "concurrent" are distinguishable at all.
    const LATENCY_CHROMS: [(&str, usize, usize); 8] = [
        ("1", 7, 3),
        ("2", 2, 2),
        ("3", 11, 1),
        ("4", 0, 2),
        ("5", 19, 4),
        ("6", 5, 1),
        ("7", 9, 2),
        ("8", 14, 3),
    ];

    let staged = StagedTree::from_tree(FixtureTree::build_chroms(&LATENCY_CHROMS));
    let files = staged.tree.matched(&[]);
    assert_eq!(files.len(), LATENCY_CHROMS.len());
    let slow = staged.throttled_store(GET_LATENCY);

    let started = Instant::now();
    let baseline = whole_object_candidates(&slow, &files, 5e-8);
    let baseline_elapsed = started.elapsed();
    let baseline_gets = staged.store.get_count();
    let baseline_bytes = staged.store.bytes_fetched();
    staged.store.reset();

    let source = CandidateSource::remote(Arc::clone(&slow));
    let started = Instant::now();
    let pruned = source.read_candidates(&files, 5e-8).expect("pruned read");
    let pruned_elapsed = started.elapsed();
    let pruned_gets = staged.store.get_count();
    let pruned_bytes = staged.store.bytes_fetched();

    assert_eq!(
        candidate_keys(&pruned),
        candidate_keys(&baseline),
        "the two arms must discover the same candidates"
    );
    println!(
        "serial whole-object: {} bytes in {} GETs, {:?}",
        baseline_bytes, baseline_gets, baseline_elapsed
    );
    let pruned_chunk_bytes = staged.column_chunk_bytes();
    let pruned_footer_bytes = staged.footer_bytes();
    println!(
        "pruned concurrent:   {} bytes in {} GETs, {:?} ({:.1}% of the bytes, {:.2}x the wall \
         clock); of those, {} column-chunk bytes and {} footer bytes",
        pruned_bytes,
        pruned_gets,
        pruned_elapsed,
        100.0 * pruned_bytes as f64 / baseline_bytes as f64,
        pruned_elapsed.as_secs_f64() / baseline_elapsed.as_secs_f64(),
        pruned_chunk_bytes,
        pruned_footer_bytes
    );
    // Split, because the two halves scale differently: the column-chunk
    // saving is what pruning buys and grows with the file, while the footer
    // is a fixed per-file cost that this fixture (20 row groups over 31
    // columns for 10k rows) exaggerates relative to a genome-wide file.
    assert!(
        pruned_chunk_bytes * 10 < baseline_bytes,
        "pruned read moved {pruned_chunk_bytes} column-chunk bytes vs {baseline_bytes} whole-object bytes"
    );
    assert!(
        pruned_bytes * 2 < baseline_bytes,
        "pruned read moved {pruned_bytes} bytes in total vs {baseline_bytes}"
    );
    // A wide margin on purpose. The measured ratio on this fixture is 0.29x
    // (79.2 ms concurrent vs 272.2 ms serial, 8 files at a 20 ms per-GET
    // wait), and the structural floor is ~1/8 of the serial arm because all
    // eight files fit inside DISCOVERY_FILE_CONCURRENCY. Asserting half
    // therefore leaves the measurement a 1.7x margin against a loaded CI
    // runner, while still failing outright if the reads go serial again --
    // which would put the ratio at or above 1.0.
    assert!(
        pruned_elapsed * 2 < baseline_elapsed,
        "pruned concurrent read took {pruned_elapsed:?}, not less than half of serial \
         {baseline_elapsed:?}"
    );
}
