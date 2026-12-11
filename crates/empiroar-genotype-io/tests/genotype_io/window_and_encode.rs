// Included into `parquet_utils_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

/// An empty interior window writes no file, so `files_written` is smaller than
/// the span of part indices the call already handed out. An appending caller
/// that advanced by `files_written` would hand the *next* call a start index
/// that is still occupied, silently overwriting a live part file.
/// `indices_consumed` is the number that is safe to advance by.
#[test]
fn empty_middle_window_consumes_its_part_index_anyway() {
    let tmp = tempdir().expect("temp dir");
    let base = tmp.path().to_str().expect("utf8 path");
    let storage = LocalStorageBackend::new();
    let schema = parquet_utils::make_genotypes_schema();

    // 6 variants at 2 rows per file → 3 windows, starting at 0, 2 and 4.
    // The middle one yields nothing.
    let source = HolePunchedSource {
        chrom: "chr1".to_string(),
        total_variants: 6,
        empty_starts: vec![2],
    };

    let result = parquet_utils::write_chrom_partitions_with_mappings_with_storage(
        base,
        "chr1",
        0,
        schema.clone(),
        &source,
        &test_write_options(2, 1),
        &storage,
    )
    .expect("write must succeed");

    assert_eq!(result.files_written, 2, "the empty window writes no file");
    assert_eq!(
        result.indices_consumed, 3,
        "all three windows own a part index, empty or not"
    );
    assert!(
        result.files_written < result.indices_consumed,
        "this test is only meaningful while the two counters disagree"
    );

    let chrom_dir = tmp.path().join("chrom=chr1");
    assert!(chrom_dir.join("part-0.parquet").exists());
    assert!(
        !chrom_dir.join("part-1.parquet").exists(),
        "the empty window must not leave a zero-row part file behind"
    );
    assert!(chrom_dir.join("part-2.parquet").exists());
}

/// The append path: a second call starting at `indices_consumed` must not touch
/// any file the first call wrote. Advancing by `files_written` instead would
/// start at index 2 and clobber the first call's `part-2.parquet`.
#[test]
fn appending_at_indices_consumed_does_not_overwrite_a_live_part_file() {
    let tmp = tempdir().expect("temp dir");
    let base = tmp.path().to_str().expect("utf8 path");
    let storage = LocalStorageBackend::new();
    let schema = parquet_utils::make_genotypes_schema();
    let options = test_write_options(2, 1);

    let first = parquet_utils::write_chrom_partitions_with_mappings_with_storage(
        base,
        "chr1",
        0,
        schema.clone(),
        &HolePunchedSource {
            chrom: "chr1".to_string(),
            total_variants: 6,
            empty_starts: vec![2],
        },
        &options,
        &storage,
    )
    .expect("first write must succeed");

    let chrom_dir = tmp.path().join("chrom=chr1");
    let part2_before = fs::read(chrom_dir.join("part-2.parquet")).expect("part-2 from first write");

    let second = parquet_utils::write_chrom_partitions_with_mappings_with_storage(
        base,
        "chr1",
        first.indices_consumed,
        schema,
        &HolePunchedSource {
            chrom: "chr1".to_string(),
            total_variants: 2,
            empty_starts: vec![],
        },
        &options,
        &storage,
    )
    .expect("second write must succeed");

    assert_eq!(second.files_written, 1);
    assert!(
        chrom_dir.join("part-3.parquet").exists(),
        "append lands past the reserved span"
    );
    assert_eq!(
        fs::read(chrom_dir.join("part-2.parquet")).expect("part-2 still readable"),
        part2_before,
        "the first call's part-2.parquet must be untouched by the append"
    );

    // And the mappings the two calls contributed name distinct files, which is
    // what keeps `metadata.json` free of duplicate `file_path` entries.
    let mut paths: Vec<String> = first
        .file_mappings
        .iter()
        .chain(second.file_mappings.iter())
        .map(|m| m.file_path.clone())
        .collect();
    let count = paths.len();
    paths.sort();
    paths.dedup();
    assert_eq!(paths.len(), count, "no two mappings may name the same file");
}

/// A source whose window starting at `failing_start` cannot be read. Every other
/// window yields its full complement of rows, so a swallowed failure is
/// indistinguishable from a shorter chromosome — which is the whole point.
struct FailingWindowSource {
    chrom: String,
    total_variants: usize,
    failing_start: usize,
}

impl VariantSource for FailingWindowSource {
    fn generate_batch(
        &self,
        chrom: &str,
        start: usize,
        count: usize,
        schema: Arc<Schema>,
    ) -> std::io::Result<RecordBatch> {
        if start == self.failing_start {
            return Err(io::Error::other(format!(
                "decode error on {chrom} at local variant {start}"
            )));
        }
        let rows = count.min(self.total_variants.saturating_sub(start));
        Ok(build_minimal_batch(schema, chrom, start, rows))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        vec![self.chrom.clone()]
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        if chrom == self.chrom {
            self.total_variants
        } else {
            0
        }
    }

    fn get_sample_ids(&self) -> Vec<String> {
        vec!["s1".to_string()]
    }
}

/// A read failure must abort the write, not shorten the dataset. A source that
/// answered a failed read with an empty batch would land here as a successful
/// call over the *surviving* windows: `Ok`, a zero exit code, and a chromosome
/// quietly missing its middle. The error has to reach the caller so the whole
/// write fails.
#[test]
fn a_failing_window_aborts_the_write_instead_of_truncating() {
    let tmp = tempdir().expect("temp dir");
    let base = tmp.path().to_str().expect("utf8 path");
    let storage = LocalStorageBackend::new();
    let schema = parquet_utils::make_genotypes_schema();

    // 6 variants at 2 rows per file → windows at 0, 2 and 4; the middle fails.
    let source = FailingWindowSource {
        chrom: "chr1".to_string(),
        total_variants: 6,
        failing_start: 2,
    };

    let err = parquet_utils::write_chrom_partitions_with_mappings_with_storage(
        base,
        "chr1",
        0,
        schema,
        &source,
        &test_write_options(2, 1),
        &storage,
    )
    .expect_err("a read failure must fail the write");

    assert!(
        err.to_string().contains("local variant 2"),
        "the error must name the window that failed, got: {err}"
    );
    assert!(
        !tmp.path()
            .join("chrom=chr1")
            .join("part-1.parquet")
            .exists(),
        "the failing window must not leave a part file behind"
    );
}

/// Truncate `bed_path` so only `readable_variants` variants can be read, leaving
/// the BIM claiming the full complement. Reading past the cut fails with an
/// unexpected EOF, which is what a corrupt or partially-transferred `.bed` looks
/// like in practice.
fn truncate_bed_after(bed_path: &Path, readable_variants: usize, num_samples: usize) {
    let bytes_per_variant = num_samples.div_ceil(4) as u64;
    let keep = 3 + bytes_per_variant * readable_variants as u64;
    File::options()
        .write(true)
        .open(bed_path)
        .expect("open bed for truncation")
        .set_len(keep)
        .expect("truncate bed");
}

/// The PLINK counterpart to [`a_failing_window_aborts_the_write_instead_of_truncating`].
/// `PlinkGenotypeSource` must not answer a `.bed` read failure with
/// `log::error!` plus an empty batch, which the writer reads as "past the end of
/// this chromosome" — so a corrupt `.bed` committed a short chromosome and exited
/// zero. The failure must reach the caller instead.
///
/// This test has teeth only because the *same* source returns an empty batch for
/// a genuinely exhausted window: swapping the error back for
/// `Ok(GenotypeBatch::default())` makes the first assertion below pass and the
/// second fail.
#[test]
fn a_truncated_bed_fails_the_plink_read_instead_of_reporting_end_of_chromosome() {
    use empiroar_genotype_io::parquet_utils::GenotypeBatchSource;

    let tmp = tempdir().expect("temp dir");
    let (bed_path, bim_path, fam_path) =
        create_test_plink_files(tmp.path()).expect("plink fixture");

    // chr1 holds BIM records 0..5; keep the first three readable.
    truncate_bed_after(&bed_path, 3, 4);
    let source = parquet_utils::PlinkGenotypeSource::new(&bed_path, &bim_path, &fam_path)
        .expect("bim and fam are intact");

    // A window entirely past the chromosome is not a failure — it is how the
    // writer learns the chromosome is done.
    let past_end = source
        .next_batch("chr1", 5, 2)
        .expect("a window past the end must not be an error");
    assert!(
        past_end.rows.is_empty(),
        "past the end of chr1 must yield zero rows"
    );

    // A window whose bytes are missing is a failure, and the error must name
    // both the chromosome and the window so the operator can find the record.
    let err = source
        .next_batch("chr1", 2, 2)
        .expect_err("reading past the truncation must fail");
    assert!(
        err.to_string().contains("chr1") && err.to_string().contains("2..4"),
        "the error must name the chromosome and the failing window, got: {err}"
    );
}

/// And the same failure reaching the writer must abort the write rather than
/// leave a silently short `chrom=chr1` behind.
#[test]
fn a_truncated_bed_aborts_the_plink_write() -> io::Result<()> {
    let tmp = tempdir()?;
    let out = tempdir()?;
    let (bed_path, bim_path, fam_path) = create_test_plink_files(tmp.path())?;
    truncate_bed_after(&bed_path, 3, 4);

    let source = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::PlinkGenotypeSource::new(&bed_path, &bim_path, &fam_path)?,
    );
    let storage = LocalStorageBackend::new();
    let base = out.path().to_str().expect("utf8 path");

    // 5 variants at 2 rows per file → windows at 0, 2 and 4. The first is fully
    // readable and the other two are not; windows are decoded concurrently, so
    // which of the two failures surfaces is not fixed.
    let err = parquet_utils::write_chrom_partitions_with_mappings_with_storage(
        base,
        "chr1",
        0,
        parquet_utils::make_genotypes_schema(),
        &source,
        &test_write_options(2, 1),
        &storage,
    )
    .expect_err("a truncated .bed must fail the write");

    assert!(
        err.to_string()
            .contains("PlinkGenotypeSource decode error on chr1"),
        "the error must name the source and chromosome that failed, got: {err}"
    );
    let chrom_dir = out.path().join("chrom=chr1");
    for part in ["part-1.parquet", "part-2.parquet"] {
        assert!(
            !chrom_dir.join(part).exists(),
            "a failing window must not leave {part} behind"
        );
    }
    Ok(())
}

/// `encode_part_file` must consume its batch iterator lazily, holding at most
/// one decoded batch at a time. Collecting every batch of the
/// file into a `Vec` and kept them alive while the encoded buffer grew,
/// multiplying peak memory by `batches_per_file`.
///
/// Measured through `Arc` strong counts on the arrays each batch was built
/// from: the probe keeps one clone of its own, so a batch still held by the
/// encoder shows a count above 1.
#[test]
fn encode_part_file_holds_at_most_one_decoded_batch() {
    use arrow::array::{ArrayRef, UInt32Array};
    use arrow::datatypes::{DataType, Field};

    struct LivenessProbe {
        schema: Arc<Schema>,
        remaining: usize,
        handed_out: Vec<ArrayRef>,
        max_live: usize,
    }

    impl Iterator for LivenessProbe {
        type Item = io::Result<RecordBatch>;

        fn next(&mut self) -> Option<Self::Item> {
            // Sampled at pull time: how many previously-yielded batches are
            // still referenced by someone other than this probe?
            let live = self
                .handed_out
                .iter()
                .filter(|array| Arc::strong_count(array) > 1)
                .count();
            self.max_live = self.max_live.max(live);

            if self.remaining == 0 {
                return None;
            }
            self.remaining -= 1;

            let pos: ArrayRef = Arc::new(UInt32Array::from(vec![1u32, 2, 3, 4]));
            self.handed_out.push(Arc::clone(&pos));
            Some(Ok(
                RecordBatch::try_new(self.schema.clone(), vec![pos]).expect("build probe batch")
            ))
        }
    }

    let tmp = tempdir().expect("temp dir");
    let base = tmp.path().to_str().expect("utf8 path");
    let storage = LocalStorageBackend::new();

    // `encode_part_file` is a general parquet encoder: it only requires a `pos`
    // UInt32 column, so a minimal schema keeps this test about liveness.
    let schema = Arc::new(Schema::new(vec![Field::new(
        "pos",
        DataType::UInt32,
        false,
    )]));
    let mut probe = LivenessProbe {
        schema: schema.clone(),
        remaining: 8,
        handed_out: Vec::new(),
        max_live: 0,
    };

    let summary = parquet_utils::encode_part_file(
        base,
        "chr1",
        0,
        schema,
        &mut probe,
        &test_write_options(4, 8),
        &storage,
    )
    .expect("encode must succeed")
    .expect("8 non-empty batches must produce a file");

    assert_eq!(summary.rows_written, 32);
    assert_eq!(summary.min_pos, 1);
    assert_eq!(summary.max_pos, 4);
    assert_eq!(
        probe.max_live, 0,
        "every batch must be dropped before the next is pulled; {} were still live",
        probe.max_live
    );
}

/// A window that yields nothing writes no file at all — not a zero-row one.
/// A zero-row part file would be a real dataset defect: it has no
/// `ChromosomeFileMapping`, so `metadata.json` would not describe it, and
/// `next_part_index` would still count it when resuming.
#[test]
fn encode_part_file_writes_nothing_for_an_empty_window() {
    use arrow::array::UInt32Array;
    use arrow::datatypes::{DataType, Field};

    let tmp = tempdir().expect("temp dir");
    let base = tmp.path().to_str().expect("utf8 path");
    let storage = LocalStorageBackend::new();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "pos",
        DataType::UInt32,
        false,
    )]));

    let empty = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from(Vec::<u32>::new()))],
    )
    .expect("build empty batch");
    let mut batches = vec![Ok(empty.clone()), Ok(empty)].into_iter();

    let summary = parquet_utils::encode_part_file(
        base,
        "chr1",
        7,
        schema,
        &mut batches,
        &test_write_options(4, 2),
        &storage,
    )
    .expect("an empty window is not an error");

    assert!(summary.is_none(), "an empty window must report no file");
    assert!(
        !tmp.path()
            .join("chrom=chr1")
            .join("part-7.parquet")
            .exists(),
        "an empty window must not write a zero-row part file"
    );
}

/// An error from the batch iterator must abort the encode and leave no file
/// behind — a half-written part file would be indistinguishable from a complete
/// one to every reader.
#[test]
fn encode_part_file_propagates_a_batch_error_without_writing() {
    use arrow::array::UInt32Array;
    use arrow::datatypes::{DataType, Field};

    let tmp = tempdir().expect("temp dir");
    let base = tmp.path().to_str().expect("utf8 path");
    let storage = LocalStorageBackend::new();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "pos",
        DataType::UInt32,
        false,
    )]));

    let good = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from(vec![1u32, 2]))],
    )
    .expect("build batch");
    let mut batches = vec![
        Ok(good),
        Err(io::Error::new(io::ErrorKind::InvalidData, "bad record 17")),
    ]
    .into_iter();

    let err = parquet_utils::encode_part_file(
        base,
        "chr1",
        0,
        schema,
        &mut batches,
        &test_write_options(2, 2),
        &storage,
    )
    .expect_err("a batch error must fail the encode");

    assert!(
        err.to_string().contains("bad record 17"),
        "the underlying reason must survive, got: {err}"
    );
    assert!(
        !tmp.path()
            .join("chrom=chr1")
            .join("part-0.parquet")
            .exists(),
        "a failed encode must not leave a part file behind"
    );
}

/// A source that records the windows it was asked for and answers each method
/// with a distinct value, so a delegation wired to the wrong method — or to a
/// default — is visible rather than merely plausible.
struct RecordingSource {
    requests: std::sync::Mutex<Vec<(String, usize, usize)>>,
}

impl RecordingSource {
    fn new() -> Self {
        Self {
            requests: std::sync::Mutex::new(Vec::new()),
        }
    }
}

impl parquet_utils::GenotypeBatchSource for RecordingSource {
    fn next_batch(
        &self,
        chrom: &str,
        start: usize,
        count: usize,
    ) -> io::Result<parquet_utils::GenotypeBatch> {
        self.requests
            .lock()
            .expect("request log")
            .push((chrom.to_string(), start, count));
        Ok(parquet_utils::GenotypeBatch::default())
    }

    fn get_chromosomes(&self) -> Vec<String> {
        vec!["chrX".to_string()]
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        if chrom == "chrX" {
            7
        } else {
            0
        }
    }

    fn get_sample_ids(&self) -> Vec<String> {
        vec!["s1".to_string(), "s2".to_string(), "s3".to_string()]
    }
}

#[test]
fn an_arc_source_forwards_every_method_to_the_one_shared_instance() -> io::Result<()> {
    // The ingest fan-out is per chromosome while a source owns a whole file, so
    // one instance must be readable through many handles. Each assertion pins a
    // different method: a delegation that forwarded `get_variants_per_chrom` as
    // `get_chromosomes().len()` would agree with a sloppier test.
    use empiroar_genotype_io::parquet_utils::GenotypeBatchSource;

    let shared = Arc::new(RecordingSource::new());
    let one = Arc::clone(&shared);
    let two = Arc::clone(&shared);

    assert_eq!(one.get_chromosomes(), vec!["chrX".to_string()]);
    assert_eq!(two.get_variants_per_chrom("chrX"), 7);
    assert_eq!(two.get_variants_per_chrom("chr1"), 0);
    assert_eq!(one.get_sample_ids().len(), 3);

    one.next_batch("chrX", 0, 4)?;
    two.next_batch("chrX", 4, 4)?;

    // Both handles reached the same instance, so the log holds both windows —
    // and holds them from a source neither handle owns exclusively.
    assert_eq!(
        *shared.requests.lock().expect("request log"),
        vec![("chrX".to_string(), 0, 4), ("chrX".to_string(), 4, 4),],
        "every handle must read through to the one shared instance"
    );
    Ok(())
}

#[test]
fn an_arc_of_a_trait_object_is_itself_a_source() -> io::Result<()> {
    // The `?Sized` half of the impl: a run that has already erased the concrete
    // format behind `dyn` must still be able to share it, which is what any
    // format whose records reference an earlier record needs — a PGEN
    // LD-compressed record's base can sit in the previous chromosome, so the
    // file can never be split across per-chromosome sources.
    use empiroar_genotype_io::parquet_utils::GenotypeBatchSource;

    let erased: Arc<dyn GenotypeBatchSource> = Arc::new(RecordingSource::new());
    let handle = Arc::clone(&erased);

    assert_eq!(handle.get_chromosomes(), vec!["chrX".to_string()]);
    assert_eq!(handle.next_batch("chrX", 0, 1)?.len(), 0);
    Ok(())
}

