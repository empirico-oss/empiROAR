//! Random access over a sharded cohort, checked against sequential decoding.
//!
//! One invariant carries this module: for every chromosome, the rows the parquet
//! writer pulls in batches must be *exactly* the rows a single front-to-back decode
//! of the same shards would produce, in the same order. Batched access seeks by
//! anchor; sequential access never seeks. If the two disagree the dataset is
//! silently wrong — right row count, right positions, wrong genotypes — and no
//! error is raised anywhere. So the oracle here decodes sequentially and the
//! assertions compare row for row, bitmap for bitmap.
//!
//! The fixtures use a deliberately tiny anchor stride. At the production stride the
//! writer only ever asks for ordinals that land on an exact anchor, which is the
//! easy case; a stride of two or three forces the fast-forward path, the
//! mid-multiallelic-site anchor, and the shard-straddling batch to be exercised by
//! ordinary requests.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use empiroar_core::chromosome;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::hard_call_rule::{HardCallChoice, HardCallRule, SourceField};
use empiroar_genotype_io::parquet_utils::{GenotypeBatchSource, OrientedVariantRow};
use empiroar_storage::shard_reader::ShardHandle;
use empiroar_vcf::cursor::RecordCursor;
use empiroar_vcf::index::ShardIndex;
use empiroar_vcf::plan::{IndexedShard, SidecarPolicy, VcfIngestPlan, VcfPlanOptions};
use empiroar_vcf::report::VcfIngestTally;
use empiroar_vcf::semantics::{MultiallelicSplitter, VcfDecodeOptions, VcfGenotypeDecoder};
use empiroar_vcf::source::VcfGenotypeSource;
use noodles::vcf::variant::RecordBuf;
use rayon::prelude::*;
use tempfile::TempDir;

const META: &str = "\
##fileformat=VCFv4.3
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
";

const SAMPLES: &[&str] = &["s1", "s2", "s3"];

fn chrom_line(samples: &[&str]) -> String {
    let mut line = String::from("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
    for sample in samples {
        line.push('\t');
        line.push_str(sample);
    }
    line.push('\n');
    line
}

/// One record. `calls` are the sample columns verbatim, so a test can put any GT
/// it likes in any sample.
fn record(chrom: &str, pos: u32, id: &str, alt: &str, format: &str, calls: &[&str]) -> String {
    format!(
        "{chrom}\t{pos}\t{id}\tA\t{alt}\t.\t.\t.\t{format}\t{}\n",
        calls.join("\t")
    )
}

/// A distinct genotype per position, so a row read at the wrong ordinal cannot
/// accidentally match the row that belongs there.
fn varied_body(chrom: &str, first_pos: u32, count: u32) -> String {
    const PATTERNS: &[[&str; 3]] = &[
        ["0/0", "0/1", "1/1"],
        ["0/1", "1/1", "./."],
        ["1/1", "./.", "0/0"],
        ["./.", "0/0", "0/1"],
        ["0|1", "0/0", "1/1"],
    ];
    (0..count)
        .map(|i| {
            let calls = &PATTERNS[(i as usize) % PATTERNS.len()];
            record(chrom, first_pos + i * 100, ".", "G", "GT", calls)
        })
        .collect()
}

fn write_text(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    let mut file = File::create(&path).unwrap();
    file.write_all(META.as_bytes()).unwrap();
    file.write_all(chrom_line(SAMPLES).as_bytes()).unwrap();
    file.write_all(body.as_bytes()).unwrap();
    file.flush().unwrap();
    path
}

fn write_bgzf(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    let mut writer = noodles::bgzf::io::Writer::new(File::create(&path).unwrap());
    writer.write_all(META.as_bytes()).unwrap();
    writer.write_all(chrom_line(SAMPLES).as_bytes()).unwrap();
    // Flushed per record so anchors land in different bgzf blocks and the
    // block-offset half of a virtual position is genuinely exercised.
    writer.flush().unwrap();
    for line in body.lines() {
        writer.write_all(line.as_bytes()).unwrap();
        writer.write_all(b"\n").unwrap();
        writer.flush().unwrap();
    }
    writer.finish().unwrap();
    path
}

fn options(stride: usize) -> VcfPlanOptions {
    VcfPlanOptions {
        stride,
        sidecar: SidecarPolicy::Off,
        ..VcfPlanOptions::default()
    }
}

fn indexed(path: &Path, options: &VcfPlanOptions) -> IndexedShard {
    let handle = ShardHandle::local(path).unwrap();
    let index = ShardIndex::build(&handle, options.stride, &options.decode, options.hard_calls)
        .expect("must index");
    IndexedShard { handle, index }
}

fn source_over(paths: &[&PathBuf], options: &VcfPlanOptions) -> VcfGenotypeSource {
    let shards = paths.iter().map(|p| indexed(p, options)).collect();
    let plan = VcfIngestPlan::from_indexed(shards, options).expect("cohort must plan");
    VcfGenotypeSource::open(Arc::new(plan)).expect("source must open")
}

/// Everything about one row that must survive random access.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RowSummary {
    id: String,
    chrom: String,
    pos: u32,
    reference: String,
    alternate: String,
    hets: Vec<u32>,
    hom_alts: Vec<u32>,
    missings: Vec<u32>,
    alt_encoded: bool,
}

impl RowSummary {
    fn of(row: &OrientedVariantRow) -> Self {
        let metadata = row.metadata();
        let genotype = row.genotype();
        Self {
            id: metadata.id.clone(),
            chrom: metadata.chrom.clone(),
            pos: metadata.pos,
            reference: metadata.ref_allele.clone(),
            alternate: metadata.alt_allele.clone(),
            hets: genotype.hets.iter().collect(),
            hom_alts: genotype.encoded_homs.iter().collect(),
            missings: genotype.missings.iter().collect(),
            alt_encoded: row.orientation().encoded_allele_is_alt,
        }
    }
}

/// Decode a chromosome front to back, seeking nothing.
///
/// This is the oracle: it walks the same shards in the same plan order but reads
/// every record in sequence, so it shares no code with the anchor table or the
/// seek path it is checking.
fn sequential_rows(source: &VcfGenotypeSource, chrom: &str) -> Vec<RowSummary> {
    let plan = source.plan();
    let decode = plan.decode_options();
    let splitter = MultiallelicSplitter::new(decode);
    let decoder = VcfGenotypeDecoder::new(decode.clone()).unwrap();

    let mut out = Vec::new();
    for span in plan.spans(chrom) {
        let shard = &plan.shards()[span.shard];
        let mut cursor = RecordCursor::open_as(&shard.handle, shard.index.format()).unwrap();
        let header = Arc::clone(cursor.header());
        let mut record = RecordBuf::default();
        while cursor.read(&mut record).unwrap() {
            let split = splitter.plan(&record).unwrap();
            if split.emitted.is_empty() {
                continue;
            }
            let canonical = chromosome::canonical(record.reference_sequence_name())
                .unwrap()
                .into_owned();
            if canonical != chrom {
                continue;
            }
            let pos = u32::try_from(usize::from(record.variant_start().unwrap())).unwrap();
            let reference = record.reference_bases().to_string();
            let alts: &[String] = record.alternate_bases().as_ref();
            for &alt_index in &split.emitted {
                let alternate = alts[alt_index].clone();
                let id = format!("{canonical}:{pos}:{reference}:{alternate}");
                let mut genotype = ETXRoaringGenotype::new(id.clone());
                decoder
                    .decode(&record, &header, alt_index, &mut genotype)
                    .unwrap();
                out.push(RowSummary {
                    id,
                    chrom: canonical.clone(),
                    pos,
                    reference: reference.clone(),
                    alternate,
                    hets: genotype.hets.iter().collect(),
                    hom_alts: genotype.encoded_homs.iter().collect(),
                    missings: genotype.missings.iter().collect(),
                    alt_encoded: genotype.orientation().encoded_allele_is_alt,
                });
            }
        }
    }
    out
}

/// Every row of a chromosome, pulled in batches of `batch` exactly as the writer
/// pulls them, stopping on the first empty batch.
fn batched_rows(source: &VcfGenotypeSource, chrom: &str, batch: usize) -> Vec<RowSummary> {
    let mut out = Vec::new();
    let mut start = 0usize;
    loop {
        let pulled = source.next_batch(chrom, start, batch).unwrap();
        if pulled.is_empty() {
            return out;
        }
        assert!(
            pulled.len() <= batch,
            "a batch must never exceed the requested count"
        );
        out.extend(pulled.rows.iter().map(RowSummary::of));
        start += pulled.len();
    }
}

/// The core assertion, run over several batch sizes because the interesting
/// failures are at boundaries: a batch equal to the stride, one below it, one
/// above it, and one larger than a whole shard.
fn assert_batched_matches_sequential(source: &VcfGenotypeSource, batch_sizes: &[usize]) {
    for chrom in source.get_chromosomes() {
        let expected = sequential_rows(source, &chrom);
        assert_eq!(
            expected.len(),
            source.get_variants_per_chrom(&chrom),
            "{chrom}: the advertised row count must match what a sequential decode yields"
        );
        for &batch in batch_sizes {
            let actual = batched_rows(source, &chrom, batch);
            assert_eq!(
                actual.len(),
                expected.len(),
                "{chrom} at batch size {batch}: row count"
            );
            for (ordinal, (got, want)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(got, want, "{chrom} ordinal {ordinal} at batch size {batch}");
            }
        }
    }
}

#[test]
fn batched_access_matches_a_sequential_decode_of_one_shard() {
    let dir = TempDir::new().unwrap();
    let path = write_text(dir.path(), "one.vcf", &varied_body("chr1", 1000, 11));
    let source = source_over(&[&path], &options(3));

    assert_batched_matches_sequential(&source, &[1, 2, 3, 4, 11, 50]);
}

#[test]
fn batched_access_matches_a_sequential_decode_across_shards() {
    let dir = TempDir::new().unwrap();
    // Alphabetical order disagrees with position order, so the plan's ordering is
    // load-bearing rather than incidental.
    let a = write_text(dir.path(), "a.vcf", &varied_body("chr1", 9000, 4));
    let b = write_text(dir.path(), "b.vcf", &varied_body("chr1", 1000, 7));
    let c = write_text(dir.path(), "c.vcf", &varied_body("chr1", 5000, 5));
    let source = source_over(&[&a, &b, &c], &options(3));

    assert_eq!(source.get_variants_per_chrom("chr1"), 16);
    assert_batched_matches_sequential(&source, &[1, 2, 3, 5, 16, 100]);
}

/// A batch whose count does not divide the sharding must be served from as many
/// shards as it spans. With shards of 3 and 4 rows, a batch of 5 starts in the
/// first and finishes in the second.
#[test]
fn a_batch_straddling_a_shard_boundary_is_served_from_both_shards() {
    let dir = TempDir::new().unwrap();
    let first = write_text(dir.path(), "first.vcf", &varied_body("chr1", 1000, 3));
    let second = write_text(dir.path(), "second.vcf", &varied_body("chr1", 5000, 4));
    let source = source_over(&[&first, &second], &options(3));

    let batch = source.next_batch("chr1", 0, 5).unwrap();
    assert_eq!(batch.len(), 5);
    let positions: Vec<u32> = batch.rows.iter().map(|r| r.metadata().pos).collect();
    assert_eq!(positions, [1000, 1100, 1200, 5000, 5100]);

    assert_batched_matches_sequential(&source, &[5]);
}

#[test]
fn batched_access_matches_a_sequential_decode_over_bgzip() {
    let dir = TempDir::new().unwrap();
    let a = write_bgzf(dir.path(), "a.vcf.gz", &varied_body("chr1", 1000, 9));
    let b = write_bgzf(dir.path(), "b.vcf.gz", &varied_body("chr1", 9000, 6));
    let source = source_over(&[&a, &b], &options(2));

    assert_batched_matches_sequential(&source, &[1, 2, 3, 7, 15]);
}

/// Each chromosome has its own ordinal space, and the writer partitions on that,
/// so a request for chr2 must not be answered with chr1's rows.
#[test]
fn each_chromosome_is_addressed_independently() {
    let dir = TempDir::new().unwrap();
    let mut body = varied_body("chr1", 1000, 5);
    body.push_str(&varied_body("chr2", 1000, 4));
    body.push_str(&varied_body("chrX", 1000, 3));
    let path = write_text(dir.path(), "wgs.vcf", &body);
    let source = source_over(&[&path], &options(2));

    assert_eq!(source.get_chromosomes(), ["chr1", "chr2", "chrX"]);
    assert_eq!(source.get_variants_per_chrom("chr1"), 5);
    assert_eq!(source.get_variants_per_chrom("chr2"), 4);
    assert_eq!(source.get_variants_per_chrom("chrX"), 3);
    assert_batched_matches_sequential(&source, &[1, 2, 3, 5]);

    for chrom in ["chr1", "chr2", "chrX"] {
        for row in source.next_batch(chrom, 0, 10).unwrap().rows {
            assert_eq!(row.metadata().chrom, chrom);
        }
    }
}

/// The ordinal space counts rows after the split, so a request can start *inside*
/// a multiallelic site. The anchor records how many of that site's rows already
/// went out; without it the read would restart at the site's first ALT and return
/// the wrong allele with a perfectly plausible position.
#[test]
fn a_request_landing_inside_a_multiallelic_site_resumes_at_the_right_alt() {
    let dir = TempDir::new().unwrap();
    let body = format!(
        "{}{}{}",
        record("chr1", 1000, ".", "G", "GT", &["0/1", "0/0", "1/1"]),
        record("chr1", 2000, ".", "G,T,C", "GT", &["0/1", "0/2", "3/3"]),
        record("chr1", 3000, ".", "G", "GT", &["1/1", "0/1", "0/0"]),
    );
    let path = write_text(dir.path(), "split.vcf", &body);
    // Stride 2 puts an anchor at ordinal 2, which is the 3-ALT site's *second*
    // row: `alt_to_skip` is 1 there.
    let source = source_over(&[&path], &options(2));

    assert_eq!(source.get_variants_per_chrom("chr1"), 5);

    let alts = |start: usize, count: usize| -> Vec<String> {
        source
            .next_batch("chr1", start, count)
            .unwrap()
            .rows
            .iter()
            .map(|r| r.metadata().alt_allele.clone())
            .collect()
    };
    // Exactly on the mid-site anchor.
    assert_eq!(alts(2, 2), ["T", "C"]);
    // One row past it, which needs the fast-forward as well as the anchor.
    assert_eq!(alts(3, 1), ["C"]);
    // The site's first row, reached from the anchor at ordinal 0.
    assert_eq!(alts(1, 1), ["G"]);
    assert_eq!(alts(0, 5), ["G", "G", "T", "C", "G"]);

    assert_batched_matches_sequential(&source, &[1, 2, 3, 4, 5]);
}

/// Under `MultiallelicPolicy::FirstAltOnly` a record contributes one row however
/// many ALTs it has, so the ordinal arithmetic differs from the split case and has
/// to be checked on its own.
#[test]
fn first_alt_only_ordinals_match_a_sequential_decode() {
    use empiroar_vcf::semantics::MultiallelicPolicy;

    let dir = TempDir::new().unwrap();
    let body = format!(
        "{}{}{}{}",
        record("chr1", 1000, ".", "G,T", "GT", &["0/1", "0/2", "1/1"]),
        record("chr1", 2000, ".", "G", "GT", &["0/0", "0/1", "1/1"]),
        record("chr1", 3000, ".", "G,T,C", "GT", &["0/1", "0/0", "2/2"]),
        record("chr1", 4000, ".", "G", "GT", &["1/1", "./.", "0/1"]),
    );
    let path = write_text(dir.path(), "firstalt.vcf", &body);
    let options = VcfPlanOptions {
        decode: VcfDecodeOptions {
            multiallelic: MultiallelicPolicy::FirstAltOnly,
            ..VcfDecodeOptions::default()
        },
        ..options(2)
    };
    let source = source_over(&[&path], &options);

    assert_eq!(source.get_variants_per_chrom("chr1"), 4);
    assert_batched_matches_sequential(&source, &[1, 2, 3, 4]);
}

/// Production calls `next_batch` from `into_par_iter()`, out of order, on `&self`.
/// A shared cursor or a cached seek position would show up here and nowhere else.
#[test]
fn concurrent_out_of_order_requests_agree_with_sequential_access() {
    let dir = TempDir::new().unwrap();
    let a = write_bgzf(dir.path(), "a.vcf.gz", &varied_body("chr1", 1000, 17));
    let b = write_bgzf(dir.path(), "b.vcf.gz", &varied_body("chr1", 9000, 13));
    let source = source_over(&[&a, &b], &options(4));

    let expected = sequential_rows(&source, "chr1");
    const BATCH: usize = 3;
    let starts: Vec<usize> = (0..expected.len()).step_by(BATCH).collect();
    // A fixed coprime stride shuffles the request order deterministically, so a
    // failure reproduces instead of appearing once in a hundred runs.
    let shuffled: Vec<usize> = (0..starts.len())
        .map(|i| starts[(i * 7) % starts.len()])
        .collect();

    let collected: HashMap<usize, Vec<RowSummary>> = shuffled
        .par_iter()
        .map(|&start| {
            let batch = source.next_batch("chr1", start, BATCH).unwrap();
            (start, batch.rows.iter().map(RowSummary::of).collect())
        })
        .collect();

    let mut actual = Vec::new();
    for start in &starts {
        actual.extend(collected[start].clone());
    }
    assert_eq!(actual, expected);
}

/// More shards than the per-thread cursor cache holds, all read from one thread in
/// a rotation that defeats it. Evicting the wrong cursor, or reusing an evicted
/// one's position, would surface as wrong rows here.
#[test]
fn reading_more_shards_than_the_cursor_cache_holds_stays_correct() {
    let dir = TempDir::new().unwrap();
    let paths: Vec<PathBuf> = (0..6)
        .map(|i| {
            write_text(
                dir.path(),
                &format!("shard-{i}.vcf"),
                &varied_body("chr1", 1000 + i * 10_000, 4),
            )
        })
        .collect();
    let refs: Vec<&PathBuf> = paths.iter().collect();
    let source = source_over(&refs, &options(2));

    let expected = sequential_rows(&source, "chr1");
    assert_eq!(expected.len(), 24);

    // One row at a time, rotating across shards rather than walking them in order.
    let mut actual = vec![None; expected.len()];
    for round in 0..4 {
        for shard in 0..6 {
            let ordinal = shard * 4 + round;
            let batch = source.next_batch("chr1", ordinal, 1).unwrap();
            assert_eq!(batch.len(), 1, "ordinal {ordinal}");
            actual[ordinal] = Some(RowSummary::of(&batch.rows[0]));
        }
    }
    let actual: Vec<RowSummary> = actual.into_iter().map(Option::unwrap).collect();
    assert_eq!(actual, expected);
}

#[test]
fn the_end_of_a_chromosome_is_an_empty_batch_and_nothing_else() {
    let dir = TempDir::new().unwrap();
    let path = write_text(dir.path(), "one.vcf", &varied_body("chr1", 1000, 4));
    let source = source_over(&[&path], &options(2));

    // Exactly at the end, past the end, a zero count, and a chromosome the cohort
    // does not carry.
    assert!(source.next_batch("chr1", 4, 10).unwrap().is_empty());
    assert!(source.next_batch("chr1", 99, 10).unwrap().is_empty());
    assert!(source.next_batch("chr1", 0, 0).unwrap().is_empty());
    assert!(source.next_batch("chr7", 0, 10).unwrap().is_empty());

    // A count overrunning the end is truncated, not refused.
    assert_eq!(source.next_batch("chr1", 3, 10).unwrap().len(), 1);
}

#[test]
fn sample_ids_come_from_the_plan_in_vcf_column_order() {
    let dir = TempDir::new().unwrap();
    let path = write_text(dir.path(), "one.vcf", &varied_body("chr1", 1000, 2));
    let source = source_over(&[&path], &options(2));

    assert_eq!(source.get_sample_ids(), ["s1", "s2", "s3"]);
    // Bitmaps index that order: sample 2 is `1/1` in the first pattern.
    let batch = source.next_batch("chr1", 0, 1).unwrap();
    let genotype = batch.rows[0].genotype();
    assert_eq!(genotype.hets.iter().collect::<Vec<_>>(), [1]);
    assert_eq!(genotype.encoded_homs.iter().collect::<Vec<_>>(), [2]);
}

/// The VCF ID column is discarded and the identity rewritten. This is a real
/// information loss, so it is pinned rather than left to be discovered: after a
/// split one rsID would name several rows, and every downstream join keys on the
/// canonical form.
#[test]
fn the_variant_id_is_rewritten_and_the_vcf_id_is_not_preserved() {
    let dir = TempDir::new().unwrap();
    let body = format!(
        "{}{}",
        record("chr1", 1000, "rs12345", "G", "GT", &["0/1", "0/0", "1/1"]),
        record("chr1", 2000, "rs999", "GT,C", "GT", &["0/1", "0/2", "0/0"]),
    );
    let path = write_text(dir.path(), "ids.vcf", &body);
    let source = source_over(&[&path], &options(2));

    let ids: Vec<String> = source
        .next_batch("chr1", 0, 10)
        .unwrap()
        .rows
        .iter()
        .map(|r| r.metadata().id.clone())
        .collect();
    assert_eq!(ids, ["chr1:1000:A:G", "chr1:2000:A:GT", "chr1:2000:A:C"]);
    assert!(
        !ids.iter().any(|id| id.contains("rs")),
        "the VCF ID must not survive: {ids:?}"
    );
    // The genotype's own copy of the identity has to agree with the metadata, or
    // parquet decode and metadata decode would disagree downstream.
    for row in source.next_batch("chr1", 0, 10).unwrap().rows {
        assert_eq!(row.genotype().variant_id, row.metadata().id);
    }
}

/// VCF REF/ALT are definitional, so a decoded row is already in its final
/// orientation and must never be marked as needing alignment.
#[test]
fn every_row_is_marked_alt_encoded() {
    let dir = TempDir::new().unwrap();
    let path = write_text(dir.path(), "one.vcf", &varied_body("chr1", 1000, 5));
    let source = source_over(&[&path], &options(2));

    let batch = source.next_batch("chr1", 0, 10).unwrap();
    batch
        .ensure_all_consistent()
        .expect("orientation must agree between the row and its bitmaps");
    for row in &batch.rows {
        assert!(row.orientation().encoded_allele_is_alt);
        assert!(!row.orientation().encoded_allele_flip);
    }
}

/// The tally counts every decoded row, and the report and the source both
/// state the one rule those rows were called by.
#[test]
fn the_tally_counts_rows_and_the_report_states_the_rule() {
    let dir = TempDir::new().unwrap();
    let a = write_text(dir.path(), "a.vcf", &varied_body("chr1", 1000, 3));
    let b = write_text(dir.path(), "b.vcf", &varied_body("chr1", 9000, 2));

    let options = options(2);
    let shards = vec![indexed(&a, &options), indexed(&b, &options)];
    let plan = VcfIngestPlan::from_indexed(shards, &options).unwrap();
    let tally = Arc::new(VcfIngestTally::new());
    let source = VcfGenotypeSource::with_tally(Arc::new(plan), Arc::clone(&tally)).unwrap();

    let _ = source.next_batch("chr1", 0, 5).unwrap();

    let file = HardCallRule::file(SourceField::Gt);
    assert_eq!(source.hard_calls(), Some(file));
    let report = tally.snapshot(source.plan().hard_calls(), source.plan().skipped());
    assert_eq!(report.rows, 5);
    assert_eq!(report.hard_calls, file);
    assert_eq!(
        serde_json::to_value(report).unwrap()["hard_calls"],
        serde_json::json!({"rule": "file", "field": "GT"})
    );
}

/// A decode error must be *reported*, never answered with a short batch: the
/// writer treats a short batch as the end of the chromosome and commits it, so a
/// swallowed failure becomes a silently truncated dataset. The message has to
/// carry enough to find the offending record, since the run dies on it.
///
/// The failing case is a `GT` allele index past the record's ALT list: the split
/// planner accepts the record, so the failure can only surface at decode time,
/// which is exactly the case an empty batch would have hidden.
#[test]
fn a_decode_failure_aborts_the_run_rather_than_returning_a_short_batch() {
    let dir = TempDir::new().unwrap();
    let body = format!(
        "{}{}",
        record("chr1", 1000, ".", "G", "GT", &["0/1", "0/0", "1/1"]),
        record("chr1", 2000, ".", "G", "GT", &["0/1", "0/9", "1/1"]),
    );
    let path = write_text(dir.path(), "broken.vcf", &body);
    let source = source_over(&[&path], &options(2));

    // The first record is fine, so this is a decode failure mid-batch and not a
    // failure to open anything.
    assert_eq!(source.next_batch("chr1", 0, 1).unwrap().len(), 1);

    let message = source
        .next_batch("chr1", 0, 2)
        .expect_err("a decode failure must be reported, not swallowed")
        .to_string();

    assert!(message.contains("VCF ingest failed"), "{message}");
    assert!(message.contains("broken.vcf"), "{message}");
    assert!(message.contains("chr1:2000"), "{message}");
}

/// An anchor that claims a record's rows all precede the ordinal it answers for
/// is refused, even at exact equality.
///
/// `index.rs` writes `alt_to_skip` from a row index, so a sound anchor always
/// points *at* one of the record's rows — never one past the last. At equality the
/// slice the reader takes is a legal empty one, so a guard testing only `>` would
/// roll silently on to the next record and serve every later ordinal one record
/// off: right count, right positions, wrong genotypes, no error anywhere. Reached
/// here by tampering with a serialized index, which is what `ShardIndex::load`
/// does with any sidecar it finds on disk.
#[test]
fn an_anchor_pointing_past_a_records_last_row_is_refused_at_exact_equality() {
    let dir = TempDir::new().unwrap();
    // Two ALTs, so the first record emits rows 0 and 1 and an anchor at ordinal 0
    // legitimately carries `alt_to_skip: 0`.
    let path = write_text(
        dir.path(),
        "one.vcf",
        &record("chr1", 1000, ".", "G,T", "GT", &["0/1", "0/2", "1/1"]),
    );
    let options = options(2);
    let handle = ShardHandle::local(&path).unwrap();
    let index =
        ShardIndex::build(&handle, options.stride, &options.decode, options.hard_calls).unwrap();

    let mut json = serde_json::to_value(&index).unwrap();
    let anchor = &mut json["chroms"]["chr1"]["anchors"][0]["alt_to_skip"];
    assert_eq!(anchor.as_u64(), Some(0), "fixture must start sound: {json}");
    *anchor = serde_json::json!(2); // == the record's emitted row count
    let tampered: ShardIndex = serde_json::from_value(json).unwrap();

    let plan = VcfIngestPlan::from_indexed(
        vec![IndexedShard {
            handle,
            index: tampered,
        }],
        &options,
    )
    .expect("the plan checks policy, not anchor arithmetic");
    let source = VcfGenotypeSource::open(Arc::new(plan)).unwrap();

    let message = source
        .next_batch("chr1", 0, 1)
        .expect_err("an anchor past the record's last row must be reported")
        .to_string();

    assert!(message.contains("VCF ingest failed"), "{message}");
    assert!(message.contains("the record yields only 2"), "{message}");
    assert!(message.contains("since the index was built"), "{message}");
    assert!(message.contains("one.vcf"), "{message}");
}

/// A cohort whose shards were indexed under one policy and read under another
/// would seek to valid ordinals pointing at the wrong variants. The plan refuses
/// the combination, so the source cannot be built in that state at all.
#[test]
fn a_source_cannot_be_built_over_a_plan_indexed_under_other_options() {
    use empiroar_vcf::semantics::MultiallelicPolicy;

    let dir = TempDir::new().unwrap();
    let path = write_text(
        dir.path(),
        "one.vcf",
        &record("chr1", 1000, ".", "G,T", "GT", &["0/1", "0/2", "1/1"]),
    );

    let split = options(2);
    let first_alt = VcfPlanOptions {
        decode: VcfDecodeOptions {
            multiallelic: MultiallelicPolicy::FirstAltOnly,
            ..VcfDecodeOptions::default()
        },
        ..options(2)
    };

    // Indexed as a split cohort, planned as a first-ALT-only one.
    let shards = vec![indexed(&path, &split)];
    let err = VcfIngestPlan::from_indexed(shards, &first_alt)
        .expect_err("a policy mismatch must be refused");
    let message = err.to_string();
    assert!(message.contains("decode policy"), "{message}");
    assert!(message.contains("roaridx"), "{message}");
}

/// Every row is called from the rule's field, whichever other fields a record
/// carries: under `dosage` the `GT` column is never consulted, even where it
/// disagrees.
#[test]
fn every_row_is_called_from_the_rules_field() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("imputed.vcf");
    std::fs::write(
        &path,
        format!(
            "{META}##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Dosage\">\n{}{}{}",
            chrom_line(SAMPLES),
            record(
                "chr1",
                1000,
                ".",
                "G",
                "GT:DS",
                &["0/0:1.0", "1/1:0.1", "./.:1.9"]
            ),
            record(
                "chr1",
                2000,
                ".",
                "G",
                "GT:DS",
                &["1/1:1.0", "0/1:0.0", "0/0:2.0"]
            ),
        ),
    )
    .unwrap();
    let options = VcfPlanOptions {
        hard_calls: Some(HardCallChoice::Dosage {
            max_dosage_distance: 0.5,
        }),
        ..options(2)
    };
    let source = source_over(&[&path], &options);

    let batch = source.next_batch("chr1", 0, 2).unwrap();
    assert_eq!(batch.len(), 2);
    for row in &batch.rows {
        assert_eq!(row.genotype().hets.iter().collect::<Vec<_>>(), [0]);
        assert_eq!(row.genotype().encoded_homs.iter().collect::<Vec<_>>(), [2]);
        assert!(row.genotype().missings.is_empty());
    }
    assert_eq!(
        source.hard_calls().unwrap().to_string(),
        "dosage (DS, max dosage distance 0.5)"
    );
}
