//! The REF check counts, and changes nothing.
//!
//! Two properties matter here and they pull in opposite directions. The check has
//! to be *sensitive* — a GRCh37 cohort ingested against a GRCh38 reference is the
//! exact mistake it exists to catch, and it is silent in every other part of the
//! pipeline. It also has to be *inert* — VCF REF is authoritative, so a check that
//! "corrected" anything would be corrupting the data to agree with a FASTA the
//! user may simply have picked wrongly.
//!
//! The third property is the one that is easy to get wrong: a reference that
//! cannot answer must not read as a reference that agrees. Those are tallied
//! apart, and the tests below pin that they are.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use empiroar_genotype_io::parquet_utils::GenotypeBatchSource;
use empiroar_storage::shard_reader::ShardHandle;
use empiroar_vcf::index::ShardIndex;
use empiroar_vcf::plan::{IndexedShard, SidecarPolicy, VcfIngestPlan, VcfPlanOptions};
use empiroar_vcf::reference_check::{ReferenceSpans, VcfReferenceCheck};
use empiroar_vcf::report::{VcfIngestReport, VcfIngestTally};
use empiroar_vcf::source::VcfGenotypeSource;
use tempfile::TempDir;

const HEADER: &str = "\
##fileformat=VCFv4.3
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2
";

/// One record with an explicit REF, so a test can make the reference disagree.
fn record(pos: u32, reference: &str, alt: &str) -> String {
    format!("chr1\t{pos}\t.\t{reference}\t{alt}\t.\t.\t.\tGT\t0/1\t1/1\n")
}

fn write_shard(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    let mut file = File::create(&path).unwrap();
    file.write_all(HEADER.as_bytes()).unwrap();
    file.write_all(body.as_bytes()).unwrap();
    file.flush().unwrap();
    path
}

fn options() -> VcfPlanOptions {
    VcfPlanOptions {
        stride: 2,
        sidecar: SidecarPolicy::Off,
        ..VcfPlanOptions::default()
    }
}

fn source_over(path: &Path) -> VcfGenotypeSource {
    let options = options();
    let handle = ShardHandle::local(path).unwrap();
    let index =
        ShardIndex::build(&handle, options.stride, &options.decode, options.hard_calls).unwrap();
    let plan = VcfIngestPlan::from_indexed(vec![IndexedShard { handle, index }], &options).unwrap();
    VcfGenotypeSource::open(Arc::new(plan)).unwrap()
}

/// A reference genome backed by a literal sequence per contig, 1-based.
///
/// Only `reference_span_at` is implemented, so every test also exercises the
/// trait's default `reference_base_at` — which is what the SNV fast path calls, and
/// therefore the one an implementation is most likely to get wrong.
struct FakeReference {
    contigs: Vec<(String, String)>,
    /// Every `(chrom, pos, len)` asked for, in order.
    calls: Mutex<Vec<(String, u32, usize)>>,
}

impl FakeReference {
    fn new(contigs: &[(&str, &str)]) -> Arc<Self> {
        Arc::new(Self {
            contigs: contigs
                .iter()
                .map(|(c, s)| (c.to_string(), s.to_string()))
                .collect(),
            calls: Mutex::new(Vec::new()),
        })
    }

    fn calls(&self) -> Vec<(String, u32, usize)> {
        self.calls.lock().unwrap().clone()
    }
}

impl ReferenceSpans for FakeReference {
    fn reference_span_at(&self, chrom: &str, pos: u32, len: usize) -> Option<String> {
        self.calls
            .lock()
            .unwrap()
            .push((chrom.to_string(), pos, len));
        let (_, sequence) = self.contigs.iter().find(|(c, _)| c == chrom)?;
        let start = usize::try_from(pos).ok()?.checked_sub(1)?;
        sequence.get(start..start + len).map(str::to_string)
    }
}

/// `chr1` positions 1..=10.
const CHR1: &str = "ACGTACGTAC";

/// Everything about a row that a passthrough decorator must leave alone.
#[derive(Debug, PartialEq, Eq)]
struct RowFingerprint {
    id: String,
    reference: String,
    alternate: String,
    pos: u32,
    alt_encoded: bool,
    hets: Vec<u32>,
    hom_alts: Vec<u32>,
}

fn fingerprints(source: &impl GenotypeBatchSource) -> Vec<RowFingerprint> {
    source
        .next_batch("chr1", 0, 100)
        .unwrap()
        .rows
        .iter()
        .map(|row| {
            let metadata = row.metadata();
            RowFingerprint {
                id: metadata.id.clone(),
                reference: metadata.ref_allele.clone(),
                alternate: metadata.alt_allele.clone(),
                pos: metadata.pos,
                alt_encoded: row.orientation().encoded_allele_is_alt,
                hets: row.genotype().hets.iter().collect(),
                hom_alts: row.genotype().encoded_homs.iter().collect(),
            }
        })
        .collect()
}

fn run(path: &Path, reference: Arc<dyn ReferenceSpans>) -> (VcfIngestReport, usize) {
    let source = source_over(path);
    let tally = Arc::new(VcfIngestTally::new());
    let (hard_calls, skipped) = (source.plan().hard_calls(), source.plan().skipped());
    let checked = VcfReferenceCheck::wrap(source, reference, Arc::clone(&tally));
    let rows = checked.next_batch("chr1", 0, 100).unwrap().len();
    (tally.snapshot(hard_calls, skipped), rows)
}

#[test]
fn matching_ref_alleles_are_counted_and_nothing_is_reported_as_wrong() {
    let dir = TempDir::new().unwrap();
    // Positions 1, 3, 5 of ACGTACGTAC are A, G, A.
    let path = write_shard(
        dir.path(),
        "match.vcf",
        &format!(
            "{}{}{}",
            record(1, "A", "T"),
            record(3, "G", "T"),
            record(5, "A", "T")
        ),
    );

    let (report, rows) = run(&path, FakeReference::new(&[("chr1", CHR1)]));

    assert_eq!(rows, 3);
    assert_eq!(report.reference_checked, 3);
    assert_eq!(report.reference_mismatched, 0);
    assert_eq!(report.reference_unavailable, 0);
    assert!(!report.reference_check_was_vacuous());
    let text = report.to_string();
    assert!(
        !text.contains("disagreeing"),
        "a clean check must not mention disagreement: {text}"
    );
    assert!(
        text.contains("all 3 row(s) checked agreed"),
        "a clean check must say so, so the run is not merely silent: {text}"
    );
}

#[test]
fn a_disagreeing_ref_allele_is_counted_as_a_mismatch() {
    let dir = TempDir::new().unwrap();
    // Position 2 is C, not T.
    let path = write_shard(
        dir.path(),
        "mismatch.vcf",
        &format!("{}{}", record(1, "A", "G"), record(2, "T", "G")),
    );

    let (report, _) = run(&path, FakeReference::new(&[("chr1", CHR1)]));

    assert_eq!(
        (report.reference_checked, report.reference_mismatched),
        (2, 1)
    );
    assert_eq!(report.reference_unavailable, 0);
    let text = report.to_string();
    assert!(text.contains("1 of 2 row(s)"), "{text}");
    assert!(
        text.contains("nothing was relabelled or dropped"),
        "the report must say the check is advisory: {text}"
    );
}

/// A soft-masked FASTA writes repeats in lower case. Comparing case-sensitively
/// would flag every variant in a repeat region, which is a large fraction of a
/// real genome — a false alarm big enough to make the check useless.
#[test]
fn a_soft_masked_reference_still_matches() {
    let dir = TempDir::new().unwrap();
    let path = write_shard(
        dir.path(),
        "masked.vcf",
        &format!("{}{}", record(1, "A", "G"), record(2, "C", "G")),
    );

    let (report, _) = run(&path, FakeReference::new(&[("chr1", "acgtacgtac")]));

    assert_eq!(report.reference_checked, 2);
    assert_eq!(report.reference_mismatched, 0);
}

/// The whole point of the third outcome. A FASTA named `1..22` against a cohort on
/// `chr1..chr22` agrees with nothing and disagrees with nothing, and a two-way
/// tally would report that as a spotless run.
#[test]
fn a_reference_that_answers_for_nothing_is_reported_as_vacuous_not_as_clean() {
    let dir = TempDir::new().unwrap();
    let path = write_shard(
        dir.path(),
        "naming.vcf",
        &format!(
            "{}{}{}",
            record(1, "A", "G"),
            record(2, "C", "G"),
            record(3, "G", "T")
        ),
    );

    // The cohort is on `chr1`; this reference only knows `1`.
    let (report, rows) = run(&path, FakeReference::new(&[("1", CHR1)]));

    assert_eq!(rows, 3, "rows still pass through");
    assert_eq!(report.reference_checked, 0);
    assert_eq!(report.reference_mismatched, 0);
    assert_eq!(report.reference_unavailable, 3);
    assert!(report.reference_check_was_vacuous());
    let text = report.to_string();
    assert!(text.contains("no bases at 3 row(s)"), "{text}");
    assert!(
        text.contains("contig") && text.contains("do not match"),
        "the vacuous case must name the likely cause: {text}"
    );
}

/// A partly-readable reference is not vacuous, and must not be described as such.
#[test]
fn a_position_past_the_end_of_a_contig_is_unavailable_not_a_mismatch() {
    let dir = TempDir::new().unwrap();
    // Position 99 is past the end of the 10-base contig.
    let path = write_shard(
        dir.path(),
        "past-end.vcf",
        &format!("{}{}", record(1, "A", "G"), record(99, "A", "G")),
    );

    let (report, _) = run(&path, FakeReference::new(&[("chr1", CHR1)]));

    assert_eq!(report.reference_checked, 1);
    assert_eq!(report.reference_mismatched, 0);
    assert_eq!(report.reference_unavailable, 1);
    assert!(
        !report.reference_check_was_vacuous(),
        "one good answer means the reference is readable"
    );
    let text = report.to_string();
    assert!(text.contains("no bases at 1 row(s)"), "{text}");
    assert!(
        !text.contains("do not match the cohort"),
        "a partly-readable reference must not be blamed on contig naming: {text}"
    );
}

/// An indel REF spans several bases, so it takes the span path rather than the
/// single-base fast path. Both the length asked for and the comparison have to be
/// right — asking for one base of a 4-base REF would match `ACGT` against `A`.
#[test]
fn a_multi_base_ref_is_compared_across_its_whole_span() {
    let dir = TempDir::new().unwrap();
    let path = write_shard(
        dir.path(),
        "indel.vcf",
        &format!(
            "{}{}",
            // Positions 1..4 are ACGT: a deletion whose REF matches.
            record(1, "ACGT", "A"),
            // Positions 5..8 are ACGT, not ACGG.
            record(5, "ACGG", "A"),
        ),
    );

    let reference = FakeReference::new(&[("chr1", CHR1)]);
    let (report, _) = run(&path, Arc::clone(&reference) as Arc<dyn ReferenceSpans>);

    assert_eq!(
        (report.reference_checked, report.reference_mismatched),
        (2, 1)
    );
    assert_eq!(
        reference.calls(),
        [("chr1".to_string(), 1, 4), ("chr1".to_string(), 5, 4)],
        "each REF must be looked up at its own full length"
    );
}

/// The SNV path asks for exactly one base, at the row's own position. Getting the
/// position off by one would still match roughly a quarter of the time, so this is
/// asserted against the recorded lookups rather than inferred from the tally.
#[test]
fn a_single_base_ref_is_looked_up_at_its_own_position_and_length() {
    let dir = TempDir::new().unwrap();
    let path = write_shard(
        dir.path(),
        "snv.vcf",
        // Positions 4 and 8 of ACGTACGTAC are both T.
        &format!("{}{}", record(4, "T", "G"), record(8, "T", "G")),
    );

    let reference = FakeReference::new(&[("chr1", CHR1)]);
    let (report, _) = run(&path, Arc::clone(&reference) as Arc<dyn ReferenceSpans>);

    assert_eq!(report.reference_mismatched, 0);
    assert_eq!(
        reference.calls(),
        [("chr1".to_string(), 4, 1), ("chr1".to_string(), 8, 1)]
    );
}

/// The decorator is a passthrough. With a reference that disagrees everywhere, the
/// rows the writer receives must be byte-for-byte what the undecorated source
/// produced — same alleles, same ID, same orientation, same bitmaps.
#[test]
fn a_mismatching_reference_changes_no_row() {
    let dir = TempDir::new().unwrap();
    let path = write_shard(
        dir.path(),
        "inert.vcf",
        &format!(
            "{}{}{}",
            record(1, "T", "G"),
            record(2, "A", "G"),
            record(3, "T", "C")
        ),
    );

    let expected = fingerprints(&source_over(&path));

    let tally = Arc::new(VcfIngestTally::new());
    let source = source_over(&path);
    let (hard_calls, skipped) = (source.plan().hard_calls(), source.plan().skipped());
    // Every base disagrees with the cohort's REF.
    let checked = VcfReferenceCheck::wrap(
        source,
        FakeReference::new(&[("chr1", "NNNNNNNNNN")]),
        Arc::clone(&tally),
    );

    assert_eq!(fingerprints(&checked), expected);
    assert_eq!(tally.snapshot(hard_calls, skipped).reference_mismatched, 3);
}

/// The decorator must forward the trait faithfully, since the writer derives its
/// entire work plan from these three answers before pulling a single batch.
#[test]
fn the_shape_of_the_dataset_is_forwarded_unchanged() {
    let dir = TempDir::new().unwrap();
    let path = write_shard(
        dir.path(),
        "shape.vcf",
        &format!(
            "{}{}{}",
            record(1, "A", "G"),
            record(2, "C", "G"),
            "chr2\t1\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\n"
        ),
    );

    let bare = source_over(&path);
    let chromosomes = bare.get_chromosomes();
    let samples = bare.get_sample_ids();
    let per_chrom: Vec<usize> = chromosomes
        .iter()
        .map(|c| bare.get_variants_per_chrom(c))
        .collect();

    let checked = VcfReferenceCheck::wrap(
        source_over(&path),
        FakeReference::new(&[("chr1", CHR1)]),
        Arc::new(VcfIngestTally::new()),
    );

    assert_eq!(checked.get_chromosomes(), chromosomes);
    assert_eq!(checked.get_sample_ids(), samples);
    for (chrom, rows) in chromosomes.iter().zip(&per_chrom) {
        assert_eq!(checked.get_variants_per_chrom(chrom), *rows);
    }
    assert_eq!(checked.hard_calls(), bare.hard_calls());
    assert!(checked.hard_calls().is_some());
    assert_eq!(checked.inner().get_chromosomes(), chromosomes);
}

/// `next_batch` is called from many rayon workers at once, so the counters have to
/// be atomic rather than merely mutable. A `Cell` here would not compile; a
/// non-atomic count under a lock-free write would lose increments.
#[test]
fn the_counters_survive_concurrent_batches() {
    use rayon::prelude::*;

    let dir = TempDir::new().unwrap();
    let body: String = (1..=10)
        .map(|pos| record(pos, &CHR1[pos as usize - 1..pos as usize], "N"))
        .collect();
    let path = write_shard(dir.path(), "concurrent.vcf", &body);

    let source = source_over(&path);
    let (hard_calls, skipped) = (source.plan().hard_calls(), source.plan().skipped());
    let tally = Arc::new(VcfIngestTally::new());
    let checked = VcfReferenceCheck::wrap(
        source,
        FakeReference::new(&[("chr1", CHR1)]),
        Arc::clone(&tally),
    );

    let seen = AtomicUsize::new(0);
    (0..10).into_par_iter().for_each(|ordinal| {
        let batch = checked.next_batch("chr1", ordinal, 1).unwrap();
        seen.fetch_add(batch.len(), Ordering::Relaxed);
    });

    assert_eq!(seen.load(Ordering::Relaxed), 10);
    let report = tally.snapshot(hard_calls, skipped);
    assert_eq!(report.reference_checked, 10, "no increment may be lost");
    assert_eq!(report.reference_mismatched, 0);
}
