//! Planning a cohort and reading batches out of it.
//!
//! The two properties that matter here cannot be checked by reading a file
//! forwards: that a batch starting anywhere returns the same rows a sequential
//! read would, and that reading over a network reads *ranges* rather than
//! whole objects. Both have their own case below.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use empiroar_genotype_io::parquet_utils::GenotypeBatchSource;
use empiroar_pgen::plan::{PgenIngestPlan, PgenPlanOptions, PgenShard};
use empiroar_pgen::{HardCallCategory, PgenGenotypeSource};
use empiroar_storage::shard_reader::ShardHandle;
use empiroar_storage::{
    ConditionalWriteError, InMemoryStorageBackend, LocalStorageBackend, ObjectVersion,
    StorageBackend, VersionedRead,
};
use tempfile::TempDir;

use super::fixture::{
    bim_text, calls, plink1_bed, psam_text, realistic_calls, sample_ids, write_fileset,
    write_fileset_with_pvar, Locus, Record, StandardBuilder,
};

fn local() -> Arc<dyn StorageBackend> {
    Arc::new(LocalStorageBackend::new())
}

fn plan(pattern: &str, storage: Arc<dyn StorageBackend>) -> PgenIngestPlan {
    PgenIngestPlan::build(pattern, &PgenPlanOptions::default(), &storage)
        .unwrap_or_else(|e| panic!("planning {pattern} failed: {e}"))
}

fn row_ids(source: &PgenGenotypeSource, chrom: &str, start: usize, count: usize) -> Vec<String> {
    source
        .next_batch(chrom, start, count)
        .unwrap()
        .rows
        .iter()
        .map(|row| row.metadata().id.clone())
        .collect()
}

/// Render one batch's genotypes as `0/1/2/.` per sample, which is the form the
/// oracle and the fixtures both speak.
fn row_calls(source: &PgenGenotypeSource, chrom: &str, start: usize, count: usize) -> Vec<String> {
    let batch = source.next_batch(chrom, start, count).unwrap();
    let samples = source.get_sample_ids().len() as u32;
    batch
        .rows
        .iter()
        .map(|row| {
            let genotype = row.genotype();
            (0..samples)
                .map(|sample| {
                    if genotype.missings.contains(sample) {
                        '.'
                    } else if genotype.hets.contains(sample) {
                        '1'
                    } else if genotype.encoded_homs.contains(sample) {
                        '2'
                    } else {
                        '0'
                    }
                })
                .collect()
        })
        .collect()
}

fn two_chromosome_fixture(dir: &Path) -> (Vec<Vec<HardCallCategory>>, Vec<Locus>, Vec<String>) {
    let samples = sample_ids(12);
    let variants: Vec<Vec<HardCallCategory>> = (0..8)
        .map(|seed| realistic_calls(samples.len(), seed))
        .collect();
    let loci: Vec<Locus> = (0..8)
        .map(|i| {
            if i < 5 {
                Locus::new("chr1", 100 + i as u32 * 10)
            } else {
                Locus::new("chr2", 500 + i as u32 * 10)
            }
        })
        .collect();

    let mut builder = StandardBuilder::new(samples.len() as u32);
    for (index, categories) in variants.iter().enumerate() {
        // Alternate the encodings so a batch crosses between record kinds, and
        // give the LD records a base that is genuinely earlier.
        builder = match index % 4 {
            0 => builder.push(Record::raw(categories)),
            1 => builder.push(Record::one_bit(
                categories,
                HardCallCategory::HomRef,
                HardCallCategory::Het,
            )),
            2 => builder.push(Record::difflist_outside(
                categories,
                HardCallCategory::HomRef,
            )),
            _ => builder.push(Record::ld(&variants[index - 1], categories)),
        };
    }
    write_fileset(dir, "cohort", &builder.build(), &loci, &samples);
    (variants, loci, samples)
}

#[test]
fn a_plan_reports_the_cohort_its_companions_describe() {
    let dir = TempDir::new().unwrap();
    let (_, _, samples) = two_chromosome_fixture(dir.path());

    let plan = plan(&dir.path().join("cohort.pgen").to_string_lossy(), local());

    assert_eq!(plan.sample_ids(), samples.as_slice());
    assert_eq!(
        plan.chromosomes(),
        &["chr1".to_string(), "chr2".to_string()]
    );
    assert_eq!(plan.rows_per_chrom("chr1"), 5);
    assert_eq!(plan.rows_per_chrom("chr2"), 3);
    assert_eq!(plan.pos_span("chr1"), Some((100, 140)));
}

#[test]
fn rows_carry_the_locus_and_alleles_from_the_pvar() {
    let dir = TempDir::new().unwrap();
    let samples = sample_ids(4);
    let variants = vec![calls("012."), calls("0.21")];
    let loci = vec![
        Locus::new("chr1", 100).alleles("AC", "A"),
        Locus::new("chr1", 200).alleles("T", "TGG"),
    ];
    let mut builder = StandardBuilder::new(4);
    for categories in &variants {
        builder = builder.push(Record::raw(categories));
    }
    write_fileset(dir.path(), "indel", &builder.build(), &loci, &samples);

    let plan = plan(&dir.path().join("indel.pgen").to_string_lossy(), local());
    let source = PgenGenotypeSource::open(Arc::new(plan));

    // Indels round-trip through the id, which is what every downstream join
    // keys on; a reader that assumed single bases would truncate them.
    assert_eq!(
        row_ids(&source, "chr1", 0, 2),
        vec!["chr1:100:AC:A".to_string(), "chr1:200:T:TGG".to_string()]
    );
    assert_eq!(row_calls(&source, "chr1", 0, 2), vec!["012.", "0.21"]);
}

/// The property the writer depends on: a batch starting anywhere must return
/// exactly the rows a full sequential read would, whatever encodings it crosses.
#[test]
fn batched_access_matches_a_sequential_read() {
    let dir = TempDir::new().unwrap();
    two_chromosome_fixture(dir.path());
    let plan = plan(&dir.path().join("cohort.pgen").to_string_lossy(), local());
    let source = PgenGenotypeSource::open(Arc::new(plan));

    for chrom in ["chr1", "chr2"] {
        let total = source.get_variants_per_chrom(chrom);
        let sequential = row_calls(&source, chrom, 0, total);

        for batch_size in 1..=total {
            let mut batched = Vec::new();
            let mut start = 0;
            while start < total {
                batched.extend(row_calls(&source, chrom, start, batch_size));
                start += batch_size;
            }
            assert_eq!(
                batched, sequential,
                "{chrom} read in batches of {batch_size} must match a single read"
            );
        }
    }
}

/// Starting mid-chromosome is the case that catches a base cached from the
/// wrong variant: an LD record read cold has to resolve its own base rather
/// than inherit whatever the previous batch left behind.
#[test]
fn a_batch_starting_at_an_ld_record_resolves_its_own_base() {
    let dir = TempDir::new().unwrap();
    two_chromosome_fixture(dir.path());
    let plan = plan(&dir.path().join("cohort.pgen").to_string_lossy(), local());
    let source = PgenGenotypeSource::open(Arc::new(plan));

    let all = row_calls(&source, "chr1", 0, 5);
    for (start, expected) in all.iter().enumerate() {
        // A fresh source, so nothing is cached from an earlier read at all.
        let cold = PgenGenotypeSource::open(Arc::new(plan_again(dir.path())));
        assert_eq!(
            row_calls(&cold, "chr1", start, 1),
            vec![expected.clone()],
            "reading variant {start} cold"
        );
    }
}

fn plan_again(dir: &Path) -> PgenIngestPlan {
    plan(&dir.join("cohort.pgen").to_string_lossy(), local())
}

#[test]
fn reading_past_the_end_of_a_chromosome_returns_an_empty_batch() {
    let dir = TempDir::new().unwrap();
    two_chromosome_fixture(dir.path());
    let plan = plan(&dir.path().join("cohort.pgen").to_string_lossy(), local());
    let source = PgenGenotypeSource::open(Arc::new(plan));

    assert!(source.next_batch("chr1", 5, 10).unwrap().rows.is_empty());
    assert!(source.next_batch("chr1", 0, 0).unwrap().rows.is_empty());
    // A request that overruns is clamped rather than refused.
    assert_eq!(source.next_batch("chr1", 3, 100).unwrap().rows.len(), 2);
}

#[test]
fn a_glob_over_several_shards_concatenates_them_in_position_order() {
    let dir = TempDir::new().unwrap();
    let samples = sample_ids(6);

    // Deliberately written so the lexically later file holds the earlier
    // positions, which is what makes the ordering rule observable.
    for (stem, base) in [("part_b", 100u32), ("part_a", 900)] {
        let variants: Vec<Vec<HardCallCategory>> = (0..3)
            .map(|s| realistic_calls(samples.len(), s + base as u64))
            .collect();
        let loci: Vec<Locus> = (0..3).map(|i| Locus::new("chr1", base + i * 10)).collect();
        let mut builder = StandardBuilder::new(samples.len() as u32);
        for categories in &variants {
            builder = builder.push(Record::raw(categories));
        }
        write_fileset(dir.path(), stem, &builder.build(), &loci, &samples);
    }

    let plan = plan(&dir.path().join("*.pgen").to_string_lossy(), local());
    assert_eq!(plan.rows_per_chrom("chr1"), 6);
    let source = PgenGenotypeSource::open(Arc::new(plan));

    let positions: Vec<u32> = source
        .next_batch("chr1", 0, 6)
        .unwrap()
        .rows
        .iter()
        .map(|row| row.metadata().pos)
        .collect();
    assert_eq!(positions, vec![100, 110, 120, 900, 910, 920]);
}

#[test]
fn a_headerless_pvar_is_read_as_a_plink1_bim() {
    let dir = TempDir::new().unwrap();
    let samples = sample_ids(4);
    let variants = vec![calls("012."), calls("2.10")];
    let loci = vec![
        Locus::new("chr1", 100).alleles("A", "G"),
        Locus::new("chr1", 200).alleles("C", "T"),
    ];
    let mut builder = StandardBuilder::new(4);
    for categories in &variants {
        builder = builder.push(Record::raw(categories));
    }
    write_fileset_with_pvar(
        dir.path(),
        "bim",
        &builder.build(),
        &bim_text(&loci),
        &samples,
    );

    let plan = plan(&dir.path().join("bim.pgen").to_string_lossy(), local());
    let source = PgenGenotypeSource::open(Arc::new(plan));

    // A .bim writes ALT before REF, so a reader that took the columns in the
    // obvious order would swap every allele pair.
    assert_eq!(
        row_ids(&source, "chr1", 0, 2),
        vec!["chr1:100:A:G".to_string(), "chr1:200:C:T".to_string()]
    );
}

#[test]
fn a_plink1_body_reads_through_the_plink1_two_bit_table() {
    let dir = TempDir::new().unwrap();
    let samples = sample_ids(4);
    let variants = vec![calls("012."), calls("2.10")];
    let loci = vec![Locus::new("chr1", 100), Locus::new("chr1", 200)];
    write_fileset(
        dir.path(),
        "legacy",
        &plink1_bed(&variants),
        &loci,
        &samples,
    );

    let plan = plan(&dir.path().join("legacy.pgen").to_string_lossy(), local());
    let source = PgenGenotypeSource::open(Arc::new(plan));

    assert_eq!(row_calls(&source, "chr1", 0, 2), vec!["012.", "2.10"]);
}

// ---------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------

fn plan_error(pattern: &str) -> String {
    PgenIngestPlan::build(pattern, &PgenPlanOptions::default(), &local())
        .map(|_| String::new())
        .unwrap_err()
        .to_string()
}

#[test]
fn a_pgen_without_its_companions_is_refused_by_name() {
    let dir = TempDir::new().unwrap();
    let samples = sample_ids(4);
    let loci = vec![Locus::new("chr1", 100)];
    let pgen = StandardBuilder::new(4)
        .push(Record::raw(&calls("012.")))
        .build();
    write_fileset(dir.path(), "whole", &pgen, &loci, &samples);

    for companion in ["pvar", "psam"] {
        let dir = TempDir::new().unwrap();
        write_fileset(dir.path(), "whole", &pgen, &loci, &samples);
        std::fs::remove_file(dir.path().join(format!("whole.{companion}"))).unwrap();

        let error = plan_error(&dir.path().join("whole.pgen").to_string_lossy());
        assert!(error.contains(&format!(".{companion}")), "{error}");
        assert!(
            error.contains("stores genotypes and nothing else"),
            "the refusal must say why the companion is not optional: {error}"
        );
    }
}

#[test]
fn shards_with_different_sample_sets_are_refused() {
    let dir = TempDir::new().unwrap();
    let pgen = StandardBuilder::new(4)
        .push(Record::raw(&calls("012.")))
        .build();
    let loci_a = vec![Locus::new("chr1", 100)];
    let loci_b = vec![Locus::new("chr1", 900)];
    write_fileset(dir.path(), "a", &pgen, &loci_a, &sample_ids(4));
    write_fileset(
        dir.path(),
        "b",
        &pgen,
        &loci_b,
        &["X".into(), "Y".into(), "Z".into(), "W".into()],
    );

    let error = plan_error(&dir.path().join("*.pgen").to_string_lossy());
    assert!(error.contains("do not share a sample set"), "{error}");
    assert!(error.contains("--pmerge-list"), "{error}");
}

#[test]
fn shards_carrying_the_same_samples_in_a_different_order_are_refused() {
    let dir = TempDir::new().unwrap();
    let pgen = StandardBuilder::new(4)
        .push(Record::raw(&calls("012.")))
        .build();
    let mut reordered = sample_ids(4);
    reordered.swap(0, 1);
    write_fileset(
        dir.path(),
        "a",
        &pgen,
        &[Locus::new("chr1", 100)],
        &sample_ids(4),
    );
    write_fileset(
        dir.path(),
        "b",
        &pgen,
        &[Locus::new("chr1", 900)],
        &reordered,
    );

    let error = plan_error(&dir.path().join("*.pgen").to_string_lossy());
    assert!(error.contains("different column orders"), "{error}");
    assert!(error.contains("--indiv-sort"), "{error}");
}

#[test]
fn shards_overlapping_on_one_chromosome_are_refused() {
    let dir = TempDir::new().unwrap();
    let samples = sample_ids(4);
    let pgen = StandardBuilder::new(4)
        .push(Record::raw(&calls("012.")))
        .push(Record::raw(&calls("0.21")))
        .build();
    write_fileset(
        dir.path(),
        "a",
        &pgen,
        &[Locus::new("chr1", 100), Locus::new("chr1", 300)],
        &samples,
    );
    write_fileset(
        dir.path(),
        "b",
        &pgen,
        &[Locus::new("chr1", 200), Locus::new("chr1", 400)],
        &samples,
    );

    let error = plan_error(&dir.path().join("*.pgen").to_string_lossy());
    assert!(error.contains("overlap on chr1"), "{error}");
}

#[test]
fn a_pvar_of_the_wrong_length_is_refused_against_the_pgen_header() {
    let dir = TempDir::new().unwrap();
    let samples = sample_ids(4);
    let pgen = StandardBuilder::new(4)
        .push(Record::raw(&calls("012.")))
        .push(Record::raw(&calls("0.21")))
        .build();
    // Three loci for a two-variant .pgen.
    write_fileset(
        dir.path(),
        "short",
        &pgen,
        &[
            Locus::new("chr1", 100),
            Locus::new("chr1", 200),
            Locus::new("chr1", 300),
        ],
        &samples,
    );

    let error = plan_error(&dir.path().join("short.pgen").to_string_lossy());
    assert!(error.contains(".pvar"), "{error}");
    assert!(error.contains("same dataset"), "{error}");
}

#[test]
fn a_multiallelic_pvar_row_is_refused_with_the_split_command() {
    let dir = TempDir::new().unwrap();
    let samples = sample_ids(4);
    let pgen = StandardBuilder::new(4)
        .push(Record::raw(&calls("012.")))
        .build();
    let pvar = "#CHROM\tPOS\tID\tREF\tALT\nchr1\t100\tv1\tA\tG,T\n";
    write_fileset_with_pvar(dir.path(), "multi", &pgen, pvar, &samples);

    let error = plan_error(&dir.path().join("multi.pgen").to_string_lossy());
    assert!(error.contains("several ALT alleles"), "{error}");
    assert!(error.contains("multiallelics=-"), "{error}");
}

#[test]
fn a_zstandard_compressed_companion_is_refused_rather_than_slurped() {
    let dir = TempDir::new().unwrap();
    let samples = sample_ids(4);
    let pgen = StandardBuilder::new(4)
        .push(Record::raw(&calls("012.")))
        .build();
    std::fs::write(dir.path().join("z.pgen"), &pgen).unwrap();
    std::fs::write(dir.path().join("z.pvar.zst"), b"not really compressed").unwrap();
    std::fs::write(dir.path().join("z.psam"), psam_text(&samples)).unwrap();

    let options = PgenPlanOptions {
        pvar: Some(dir.path().join("z.pvar.zst").to_string_lossy().into_owned()),
        ..Default::default()
    };
    let error = PgenIngestPlan::build(
        &dir.path().join("z.pgen").to_string_lossy(),
        &options,
        &local(),
    )
    .map(|_| String::new())
    .unwrap_err()
    .to_string();

    assert!(error.contains("cannot be read at an offset"), "{error}");
    assert!(error.contains("--make-just-pvar"), "{error}");
}

#[test]
fn a_psam_listing_a_sample_twice_is_refused() {
    let dir = TempDir::new().unwrap();
    let pgen = StandardBuilder::new(4)
        .push(Record::raw(&calls("012.")))
        .build();
    write_fileset(
        dir.path(),
        "dup",
        &pgen,
        &[Locus::new("chr1", 100)],
        &["A".into(), "B".into(), "B".into(), "C".into()],
    );

    let error = plan_error(&dir.path().join("dup.pgen").to_string_lossy());
    assert!(error.contains("more than once"), "{error}");
}

#[test]
fn naming_one_companion_for_a_multi_shard_glob_is_refused() {
    let dir = TempDir::new().unwrap();
    let samples = sample_ids(4);
    let pgen = StandardBuilder::new(4)
        .push(Record::raw(&calls("012.")))
        .build();
    write_fileset(dir.path(), "a", &pgen, &[Locus::new("chr1", 100)], &samples);
    write_fileset(dir.path(), "b", &pgen, &[Locus::new("chr1", 900)], &samples);

    let options = PgenPlanOptions {
        pvar: Some(dir.path().join("a.pvar").to_string_lossy().into_owned()),
        ..Default::default()
    };
    let error = PgenIngestPlan::build(
        &dir.path().join("*.pgen").to_string_lossy(),
        &options,
        &local(),
    )
    .map(|_| String::new())
    .unwrap_err()
    .to_string();
    assert!(error.contains("matched 2 shards"), "{error}");
}

// ---------------------------------------------------------------------------
// Cloud reads
// ---------------------------------------------------------------------------

/// Counts what a read actually asks the object store for, so "ranged reads, no
/// whole-object download" is a measured property rather than a claim.
#[derive(Debug)]
struct SpyBackend {
    inner: InMemoryStorageBackend,
    ranges: Mutex<Vec<(String, u64, usize)>>,
    whole_reads: AtomicUsize,
}

impl SpyBackend {
    fn new() -> Self {
        Self {
            inner: InMemoryStorageBackend::new(),
            ranges: Mutex::new(Vec::new()),
            whole_reads: AtomicUsize::new(0),
        }
    }

    fn whole_reads_of(&self, suffix: &str) -> usize {
        let _ = suffix;
        self.whole_reads.load(Ordering::SeqCst)
    }

    fn bytes_ranged(&self) -> usize {
        self.ranges
            .lock()
            .unwrap()
            .iter()
            .map(|(_, _, len)| *len)
            .sum()
    }
}

impl StorageBackend for SpyBackend {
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
        true
    }
    fn write_file(&self, path: &str, data: Vec<u8>) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.write_file(path, data)
    }
    fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        self.whole_reads.fetch_add(1, Ordering::SeqCst);
        self.inner.read_file(path)
    }
    fn read_range(
        &self,
        path: &str,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        self.ranges
            .lock()
            .unwrap()
            .push((path.to_string(), offset, len));
        // Served from the inner map rather than through `self.read_file`, so
        // the counter really does mean "the caller asked for a whole object".
        let data = self.inner.read_file(path)?;
        let start = (offset as usize).min(data.len());
        let end = start.saturating_add(len).min(data.len());
        Ok(data[start..end].to_vec())
    }
    fn file_size(&self, path: &str) -> Result<u64, Box<dyn Error + Send + Sync>> {
        let data = self.inner.read_file(path)?;
        Ok(data.len() as u64)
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
    fn read_file_with_version(
        &self,
        path: &str,
    ) -> Result<Option<VersionedRead>, Box<dyn Error + Send + Sync>> {
        self.inner.read_file_with_version(path)
    }
    fn write_file_conditional(
        &self,
        path: &str,
        data: Vec<u8>,
        expected: Option<&ObjectVersion>,
    ) -> Result<ObjectVersion, ConditionalWriteError> {
        self.inner.write_file_conditional(path, data, expected)
    }
}

/// The cloud contract: the same bytes over an object store, read as ranges.
#[test]
fn a_remote_fileset_reads_the_same_rows_as_a_local_one() {
    let dir = TempDir::new().unwrap();
    two_chromosome_fixture(dir.path());
    let local_plan = plan(&dir.path().join("cohort.pgen").to_string_lossy(), local());
    let expected = row_calls(
        &PgenGenotypeSource::open(Arc::new(local_plan)),
        "chr1",
        0,
        5,
    );

    let spy = Arc::new(SpyBackend::new());
    let mut uris = HashMap::new();
    for extension in ["pgen", "pvar", "psam"] {
        let bytes = std::fs::read(dir.path().join(format!("cohort.{extension}"))).unwrap();
        let uri = format!("gs://bucket/cohort/cohort.{extension}");
        spy.write_file(&uri, bytes).unwrap();
        uris.insert(extension, uri);
    }
    // The writes above went through `write_file`, not `read_file`.
    let storage: Arc<dyn StorageBackend> = spy.clone();

    // Handles are built directly rather than through a glob, because expanding
    // one against a `gs://` prefix would reach the real object store instead of
    // this backend. What is under test is the read path, not the listing.
    let handle = |extension: &str| {
        ShardHandle::remote(Arc::clone(&storage), uris[extension].clone(), 4096)
            .expect("a remote handle must open")
    };
    let shard = PgenShard::open(handle("pgen"), handle("pvar"), &handle("psam"))
        .expect("a remote fileset must open");
    let remote = PgenIngestPlan::from_shards(vec![shard], None).expect("a remote cohort must plan");
    let source = PgenGenotypeSource::open(Arc::new(remote));
    assert_eq!(row_calls(&source, "chr1", 0, 5), expected);

    assert_eq!(
        spy.whole_reads_of("pgen"),
        0,
        "no object may be downloaded whole: the point of ranged reads is that a cohort larger \
         than local disk still reads"
    );
    assert!(
        spy.bytes_ranged() > 0,
        "the read must actually have gone through ranged requests"
    );
}
