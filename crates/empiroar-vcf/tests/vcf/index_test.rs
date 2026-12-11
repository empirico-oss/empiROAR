//! The anchor table: what the parquet writer's random access rests on.
//!
//! Two things here are worth more than the rest of the file. First, that
//! **ordinals count rows, not lines** — a multiallelic site must contribute its
//! full row count to the anchor spacing, and an anchor landing mid-site must
//! record how many of that site's rows already went out. Second, that a seek to
//! an anchor genuinely arrives at the record the anchor claims, for plain text
//! *and* for bgzf, because those use two different position spaces behind one
//! `u64`.
//!
//! Everything is driven through real files and the real cursor rather than
//! hand-built structs: an anchor that is arithmetically right but off by one
//! record is exactly the bug that produces a silently wrong dataset.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use empiroar_core::hard_call_rule::HardCallChoice;
use empiroar_storage::shard_reader::ShardHandle;
use empiroar_storage::{LocalStorageBackend, StorageBackend};
use empiroar_vcf::cursor::{RecordCursor, ShardFormat};
use empiroar_vcf::index::{sidecar_uri_for, ShardIndex, ShardIndexError, SIDECAR_FORMAT_VERSION};
use empiroar_vcf::plan::{VcfIngestPlan, VcfPlanOptions};
use empiroar_vcf::semantics::{
    MultiallelicPolicy, SymbolicAltPolicy, UnknownContigPolicy, VcfDecodeOptions,
};
use noodles::vcf::variant::RecordBuf;
use tempfile::TempDir;

const HEADER: &str = "\
##fileformat=VCFv4.3
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2
";

/// One biallelic record with two hom-ref samples.
fn row(chrom: &str, pos: u32, alt: &str) -> String {
    format!("{chrom}\t{pos}\t.\tA\t{alt}\t.\t.\t.\tGT\t0/0\t0/1\n")
}

fn write_text(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    let mut file = File::create(&path).expect("fixture must be writable");
    file.write_all(HEADER.as_bytes()).unwrap();
    file.write_all(body.as_bytes()).unwrap();
    file.flush().unwrap();
    path
}

fn write_bgzf(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    let mut writer = noodles::bgzf::io::Writer::new(File::create(&path).unwrap());
    writer.write_all(HEADER.as_bytes()).unwrap();
    // Flushed between records so the fixture spans several bgzf blocks and the
    // anchors therefore exercise the block-offset half of a virtual position,
    // not just the within-block half.
    writer.flush().unwrap();
    for line in body.lines() {
        writer.write_all(line.as_bytes()).unwrap();
        writer.write_all(b"\n").unwrap();
        writer.flush().unwrap();
    }
    writer.finish().unwrap();
    path
}

fn handle(path: &Path) -> ShardHandle {
    ShardHandle::local(path).expect("fixture must be stat-able")
}

fn build(path: &Path, stride: usize) -> ShardIndex {
    ShardIndex::build(&handle(path), stride, &VcfDecodeOptions::default(), None)
        .expect("fixture must index")
}

/// Read the record an anchor points at, following the anchor exactly as the
/// production seek path does.
fn record_at(path: &Path, index: &ShardIndex, chrom: &str, ordinal: usize) -> (String, u32) {
    let hint = index
        .seek_hint(chrom, ordinal)
        .unwrap_or_else(|| panic!("ordinal {ordinal} must be anchored"));
    let mut cursor = RecordCursor::open_as(&handle(path), index.format()).unwrap();
    cursor.seek(hint.anchor.virtual_position).unwrap();
    cursor.skip_records(hint.anchor.lines_to_skip).unwrap();
    let mut record = RecordBuf::default();
    assert!(
        cursor.read(&mut record).unwrap(),
        "anchor must land on a record, not at end of file"
    );
    (
        record.reference_sequence_name().to_string(),
        u32::try_from(usize::from(record.variant_start().unwrap())).unwrap(),
    )
}

#[test]
fn anchors_are_spaced_one_per_stride_rows() {
    let dir = TempDir::new().unwrap();
    let body: String = (1..=5).map(|i| row("chr1", i * 100, "G")).collect();
    let path = write_text(dir.path(), "a.vcf", &body);

    let index = build(&path, 2);

    assert_eq!(index.emitted_rows("chr1"), 5);
    // Rows 0, 2 and 4 are anchored; 1 and 3 are reached by advancing one row.
    assert_eq!(index.chrom_anchors("chr1").unwrap().anchor_count(), 3);
    assert_eq!(index.pos_span("chr1"), Some((100, 500)));
    assert_eq!(index.chroms(), ["chr1"]);
    assert_eq!(index.sample_ids(), ["s1", "s2"]);
}

/// The load-bearing property of the whole module: a 3-ALT line contributes three
/// rows, so ordinals and line numbers diverge and the anchor for a mid-site
/// ordinal must say how many of that site's rows are already spoken for.
#[test]
fn ordinals_count_rows_not_lines_across_a_multiallelic_site() {
    let dir = TempDir::new().unwrap();
    let body = format!(
        "{}{}{}",
        row("chr1", 100, "G"),
        row("chr1", 200, "G,T,C"),
        row("chr1", 300, "G"),
    );
    let path = write_text(dir.path(), "multi.vcf", &body);

    let index = build(&path, 2);

    // 1 + 3 + 1 rows from 3 lines.
    assert_eq!(index.emitted_rows("chr1"), 5);

    // Row 2 is the *second* ALT of the record at POS 200, so its anchor points
    // at that record and discards the record's first row.
    let hint = index.seek_hint("chr1", 2).expect("row 2 must be anchored");
    assert_eq!(hint.anchor.alt_to_skip, 1);
    assert_eq!(hint.rows_to_advance, 0);
    assert_eq!(
        record_at(&path, &index, "chr1", 2),
        ("chr1".to_string(), 200)
    );

    // Row 4 is the record at POS 300 — reachable only if rows 1..3 were all
    // counted against POS 200.
    let hint = index.seek_hint("chr1", 4).expect("row 4 must be anchored");
    assert_eq!(hint.anchor.alt_to_skip, 0);
    assert_eq!(
        record_at(&path, &index, "chr1", 4),
        ("chr1".to_string(), 300)
    );
}

#[test]
fn a_non_stride_ordinal_is_reached_by_advancing_from_the_previous_anchor() {
    let dir = TempDir::new().unwrap();
    let body: String = (1..=7).map(|i| row("chr1", i * 100, "G")).collect();
    let path = write_text(dir.path(), "a.vcf", &body);

    let index = build(&path, 3);

    let hint = index.seek_hint("chr1", 5).unwrap();
    assert_eq!(hint.rows_to_advance, 2, "row 5 is two rows past anchor 1");
    // The anchor itself is row 3, so the seek lands on POS 400 and the caller
    // advances from there.
    assert_eq!(
        record_at(&path, &index, "chr1", 5),
        ("chr1".to_string(), 400)
    );

    // Every exact multiple of the stride needs no advancing at all, which is the
    // only case the parquet writer ever asks for.
    for ordinal in [0, 3, 6] {
        assert_eq!(
            index.seek_hint("chr1", ordinal).unwrap().rows_to_advance,
            0,
            "ordinal {ordinal} is a stride multiple and must land exactly"
        );
    }
}

#[test]
fn a_seek_hint_outside_the_shard_is_none_rather_than_an_error() {
    let dir = TempDir::new().unwrap();
    let path = write_text(dir.path(), "a.vcf", &row("chr1", 100, "G"));

    let index = build(&path, 1000);

    assert!(index.seek_hint("chr1", 1).is_none(), "past the last row");
    assert!(index.seek_hint("chr2", 0).is_none(), "absent chromosome");
    assert_eq!(index.emitted_rows("chr2"), 0);
    assert_eq!(index.pos_span("chr2"), None);
}

/// bgzip positions are `(block offset, offset in block)` pairs, not byte
/// offsets. The sidecar stores both spaces in one `u64`, so this is the test
/// that the wrong space is not being written for the wrong format.
#[test]
fn anchors_seek_correctly_in_a_bgzipped_shard() {
    let dir = TempDir::new().unwrap();
    let body: String = (1..=6).map(|i| row("chr1", i * 100, "G")).collect();
    let path = write_bgzf(dir.path(), "a.vcf.gz", &body);

    let index = build(&path, 2);
    assert_eq!(index.format(), ShardFormat::VcfBgzf);
    assert_eq!(index.emitted_rows("chr1"), 6);

    for (ordinal, expected_pos) in [(0, 100), (2, 300), (4, 500)] {
        assert_eq!(
            record_at(&path, &index, "chr1", ordinal),
            ("chr1".to_string(), expected_pos),
            "anchor for row {ordinal} must land on POS {expected_pos}"
        );
    }
}

/// Both encodings must agree on row counts and spans; only the anchor numbers
/// differ. A divergence here means the text path is miscounting something the
/// bgzf path gets right, or vice versa.
#[test]
fn text_and_bgzip_shards_of_the_same_data_index_identically() {
    let dir = TempDir::new().unwrap();
    let body = format!(
        "{}{}{}",
        row("chr1", 100, "G"),
        row("chr1", 200, "G,T"),
        row("chr2", 100, "G"),
    );
    let text = build(&write_text(dir.path(), "a.vcf", &body), 2);
    let gz = build(&write_bgzf(dir.path(), "a.vcf.gz", &body), 2);

    assert_eq!(text.chroms(), gz.chroms());
    assert_eq!(text.emitted_rows("chr1"), gz.emitted_rows("chr1"));
    assert_eq!(text.emitted_rows("chr2"), gz.emitted_rows("chr2"));
    assert_eq!(text.pos_span("chr1"), gz.pos_span("chr1"));
    assert_eq!(text.total_anchors(), gz.total_anchors());
}

#[test]
fn each_chromosome_gets_its_own_row_count_and_span() {
    let dir = TempDir::new().unwrap();
    let body = format!(
        "{}{}{}{}",
        row("chr1", 100, "G"),
        row("chr1", 900, "G"),
        row("chr2", 50, "G"),
        row("chrX", 7, "G"),
    );
    let path = write_text(dir.path(), "a.vcf", &body);

    let index = build(&path, 1000);

    assert_eq!(index.chroms(), ["chr1", "chr2", "chrX"]);
    assert_eq!(index.emitted_rows("chr1"), 2);
    assert_eq!(index.pos_span("chr1"), Some((100, 900)));
    assert_eq!(index.pos_span("chr2"), Some((50, 50)));
    assert_eq!(index.pos_span("chrX"), Some((7, 7)));
    assert_eq!(index.total_emitted_rows(), 4);
}

/// `1` and `chr1` are the same chromosome, and the index keys on the canonical
/// form the parquet partition path uses. Treating them as two blocks would both
/// double-count and trip the contiguity check.
#[test]
fn non_canonical_spellings_collapse_into_one_chromosome_block() {
    let dir = TempDir::new().unwrap();
    let body = format!("{}{}", row("1", 100, "G"), row("chr1", 200, "G"));
    let path = write_text(dir.path(), "a.vcf", &body);

    let index = build(&path, 1000);

    assert_eq!(index.chroms(), ["chr1"]);
    assert_eq!(index.emitted_rows("chr1"), 2);
    assert_eq!(index.pos_span("chr1"), Some((100, 200)));
}

#[test]
fn a_chromosome_that_reappears_after_another_is_refused() {
    let dir = TempDir::new().unwrap();
    let body = format!(
        "{}{}{}",
        row("chr1", 100, "G"),
        row("chr2", 100, "G"),
        row("chr1", 200, "G"),
    );
    let path = write_text(dir.path(), "interleaved.vcf", &body);

    let err = ShardIndex::build(&handle(&path), 1000, &VcfDecodeOptions::default(), None)
        .expect_err("interleaved chromosomes must be refused");

    let msg = err.to_string();
    assert!(msg.contains("record 3"), "must name the record: {msg}");
    assert!(msg.contains("chr1"), "must name the chromosome: {msg}");
    assert!(msg.contains("bcftools sort"), "must say how to fix: {msg}");
}

#[test]
fn a_position_going_backwards_within_a_chromosome_is_refused() {
    let dir = TempDir::new().unwrap();
    let body = format!("{}{}", row("chr1", 500, "G"), row("chr1", 400, "G"));
    let path = write_text(dir.path(), "unsorted.vcf", &body);

    let err = ShardIndex::build(&handle(&path), 1000, &VcfDecodeOptions::default(), None)
        .expect_err("descending positions must be refused");

    let msg = err.to_string();
    assert!(msg.contains("record 2"), "must name the record: {msg}");
    assert!(msg.contains("400") && msg.contains("500"), "msg: {msg}");
    assert!(msg.contains("bcftools sort"), "must say how to fix: {msg}");
}

/// Equal consecutive positions are legal and common — two ALTs written as two
/// lines, or an SNV and an indel at one site. Only a *decrease* is an error.
#[test]
fn repeated_positions_are_accepted() {
    let dir = TempDir::new().unwrap();
    let body = format!("{}{}", row("chr1", 100, "G"), row("chr1", 100, "T"));
    let path = write_text(dir.path(), "dup.vcf", &body);

    let index = build(&path, 1000);
    assert_eq!(index.emitted_rows("chr1"), 2);
    assert_eq!(index.pos_span("chr1"), Some((100, 100)));
}

#[test]
fn an_unrecognised_contig_aborts_the_build_by_default() {
    let dir = TempDir::new().unwrap();
    let body = format!("{}{}", row("chr1", 100, "G"), row("GL000191.1", 5, "G"));
    let path = write_text(dir.path(), "decoy.vcf", &body);

    let err = ShardIndex::build(&handle(&path), 1000, &VcfDecodeOptions::default(), None)
        .expect_err("an unplaced contig must be refused by default");

    let msg = err.to_string();
    assert!(msg.contains("record 2"), "must name the record: {msg}");
    assert!(msg.contains("GL000191.1"), "must quote the contig: {msg}");
}

#[test]
fn skipped_contigs_are_dropped_and_tallied() {
    let dir = TempDir::new().unwrap();
    let body = format!(
        "{}{}{}",
        row("chr1", 100, "G"),
        row("GL000191.1", 5, "G,T"),
        row("chr1", 200, "G"),
    );
    let path = write_text(dir.path(), "decoy.vcf", &body);

    let options = VcfDecodeOptions {
        unknown_contig: UnknownContigPolicy::Skip,
        ..Default::default()
    };
    let index =
        ShardIndex::build(&handle(&path), 1000, &options, None).expect("skipping must succeed");

    assert_eq!(index.chroms(), ["chr1"]);
    assert_eq!(index.emitted_rows("chr1"), 2);
    // Both ALTs of the decoy record are counted, not just the record.
    assert_eq!(index.skipped().unknown_contig, 2);
    assert_eq!(index.skipped().total(), 2);

    // The dropped record must not have interrupted chr1's block, or the
    // contiguity check would have fired on record 3.
    assert_eq!(index.pos_span("chr1"), Some((100, 200)));
}

#[test]
fn other_deliberate_drops_are_tallied_separately() {
    let dir = TempDir::new().unwrap();
    let body = format!("{}{}", row("chr1", 100, "G,T,C"), row("chr1", 200, "G,*"));
    let path = write_text(dir.path(), "drops.vcf", &body);

    let options = VcfDecodeOptions {
        multiallelic: MultiallelicPolicy::FirstAltOnly,
        symbolic_alt: SymbolicAltPolicy::Skip,
        ..Default::default()
    };
    let index = ShardIndex::build(&handle(&path), 1000, &options, None).unwrap();

    assert_eq!(index.emitted_rows("chr1"), 2, "one row per record");
    // Record 1 drops ALTs 2 and 3; record 2 drops ALT 2. All are NotFirstAlt:
    // FirstAltOnly stops considering them before the symbolic check sees them.
    assert_eq!(index.skipped().not_first_alt, 3);
    assert_eq!(index.skipped().symbolic_alt, 0);
}

#[test]
fn a_sidecar_round_trips_and_is_reused() {
    let dir = TempDir::new().unwrap();
    let body: String = (1..=4).map(|i| row("chr1", i * 100, "G")).collect();
    let path = write_text(dir.path(), "a.vcf", &body);
    let storage = LocalStorageBackend::new();
    let options = VcfDecodeOptions::default();
    let sidecar = sidecar_uri_for(path.to_str().unwrap());

    let built = build(&path, 2);
    built.store(&storage, &sidecar).expect("sidecar must write");
    assert!(storage.file_exists(&sidecar).unwrap());

    let loaded = ShardIndex::load(&storage, &sidecar, &handle(&path), 2, &options, None)
        .expect("load must not fail")
        .expect("a fresh sidecar must be reusable");

    assert_eq!(loaded, built, "a reloaded index must be identical");
}

#[test]
fn an_absent_sidecar_is_a_cache_miss_not_an_error() {
    let dir = TempDir::new().unwrap();
    let path = write_text(dir.path(), "a.vcf", &row("chr1", 100, "G"));

    let loaded = ShardIndex::load(
        &LocalStorageBackend::new(),
        &sidecar_uri_for(path.to_str().unwrap()),
        &handle(&path),
        2,
        &VcfDecodeOptions::default(),
        None,
    )
    .expect("a missing sidecar must not fail the run");

    assert!(loaded.is_none());
}

/// A decode-policy change leaves the shard byte-identical while changing how
/// many rows a record yields. This is the invalidation a file-only fingerprint
/// would miss, and missing it means anchors pointing at the wrong variants.
#[test]
fn a_decode_policy_change_forces_a_rebuild() {
    let dir = TempDir::new().unwrap();
    let path = write_text(dir.path(), "a.vcf", &row("chr1", 100, "G,T"));
    let storage = LocalStorageBackend::new();
    let sidecar = sidecar_uri_for(path.to_str().unwrap());

    build(&path, 2).store(&storage, &sidecar).unwrap();

    let changed = VcfDecodeOptions {
        multiallelic: MultiallelicPolicy::FirstAltOnly,
        ..Default::default()
    };
    let loaded = ShardIndex::load(&storage, &sidecar, &handle(&path), 2, &changed, None).unwrap();
    assert!(
        loaded.is_none(),
        "a sidecar built under another split policy must not be reused"
    );

    // Control: the original policy still matches, so the miss above is the
    // policy change and not a fingerprint that never matches anything.
    assert!(
        ShardIndex::load(
            &storage,
            &sidecar,
            &handle(&path),
            2,
            &VcfDecodeOptions::default(),
            None,
        )
        .unwrap()
        .is_some(),
        "the original policy must still hit"
    );
}

#[test]
fn a_rewritten_shard_forces_a_rebuild() {
    let dir = TempDir::new().unwrap();
    let path = write_text(dir.path(), "a.vcf", &row("chr1", 100, "G"));
    let storage = LocalStorageBackend::new();
    let options = VcfDecodeOptions::default();
    let sidecar = sidecar_uri_for(path.to_str().unwrap());

    build(&path, 2).store(&storage, &sidecar).unwrap();

    // Appending changes the size, which is caught even where mtime granularity
    // is too coarse to notice a write this fast.
    let body = format!("{}{}", row("chr1", 100, "G"), row("chr1", 200, "G"));
    write_text(dir.path(), "a.vcf", &body);

    assert!(
        ShardIndex::load(&storage, &sidecar, &handle(&path), 2, &options, None)
            .unwrap()
            .is_none(),
        "a sidecar for a shorter file must not be reused"
    );
}

#[test]
fn a_stride_change_forces_a_rebuild() {
    let dir = TempDir::new().unwrap();
    let body: String = (1..=4).map(|i| row("chr1", i * 100, "G")).collect();
    let path = write_text(dir.path(), "a.vcf", &body);
    let storage = LocalStorageBackend::new();
    let options = VcfDecodeOptions::default();
    let sidecar = sidecar_uri_for(path.to_str().unwrap());

    build(&path, 2).store(&storage, &sidecar).unwrap();

    assert!(
        ShardIndex::load(&storage, &sidecar, &handle(&path), 4, &options, None)
            .unwrap()
            .is_none(),
        "anchors every 2 rows cannot serve a stride-4 request"
    );
}

#[test]
fn a_corrupt_sidecar_is_ignored_rather_than_fatal() {
    let dir = TempDir::new().unwrap();
    let path = write_text(dir.path(), "a.vcf", &row("chr1", 100, "G"));
    let storage = LocalStorageBackend::new();
    let sidecar = sidecar_uri_for(path.to_str().unwrap());
    storage
        .write_file(&sidecar, b"{ not json".to_vec())
        .unwrap();

    let loaded = ShardIndex::load(
        &storage,
        &sidecar,
        &handle(&path),
        2,
        &VcfDecodeOptions::default(),
        None,
    )
    .expect("a corrupt cache must not fail the run");

    assert!(loaded.is_none());
}

/// An empty shard is a legal input a bulk glob will eventually contain. It must
/// plan as contributing nothing rather than failing or reporting phantom rows.
#[test]
fn a_header_only_shard_indexes_to_zero_rows() {
    let dir = TempDir::new().unwrap();
    let path = write_text(dir.path(), "empty.vcf", "");

    let index = build(&path, 1000);

    assert!(index.chroms().is_empty());
    assert_eq!(index.total_emitted_rows(), 0);
    assert_eq!(index.total_anchors(), 0);
    assert_eq!(index.sample_ids(), ["s1", "s2"]);
}

/// The stride is what keeps the table small; a regression to per-row anchors
/// would still pass every correctness test above while costing 8.4 GB on a
/// whole-genome cohort.
#[test]
fn anchor_count_scales_with_the_stride_not_the_row_count() {
    let dir = TempDir::new().unwrap();
    let body: String = (1..=100).map(|i| row("chr1", i * 10, "G")).collect();
    let path = write_text(dir.path(), "a.vcf", &body);

    assert_eq!(build(&path, 10).total_anchors(), 10);
    assert_eq!(build(&path, 100).total_anchors(), 1);
    assert_eq!(build(&path, 1).total_anchors(), 100);
}

fn write_with_formats(dir: &Path, name: &str, formats: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(
        &path,
        format!(
            "##fileformat=VCFv4.3\n{formats}\
             #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2\n{body}"
        ),
    )
    .unwrap();
    path
}

const GT_GP_FORMATS: &str = "\
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype posteriors\">
";

const PROBABILITY: HardCallChoice = HardCallChoice::Probability {
    min_probability: 0.9,
};

/// One run reads one field, so a record without it is refused before any part
/// file exists, naming the shard and the record rather than the sample.
#[test]
fn a_record_without_the_rules_field_is_refused_naming_the_shard_and_record() {
    let dir = TempDir::new().unwrap();
    let body = "chr1\t100\t.\tA\tG\t.\t.\t.\tGT:GP\t0/1:0,1,0\t0/0:1,0,0\n\
                chr1\t200\t.\tA\tG\t.\t.\t.\tGT\t0/1\t0/0\n";
    let path = write_with_formats(dir.path(), "imputed.vcf", GT_GP_FORMATS, body);

    let err = ShardIndex::build(
        &handle(&path),
        1000,
        &VcfDecodeOptions::default(),
        Some(PROBABILITY),
    )
    .expect_err("a record without GP must be refused under probability");

    let msg = err.to_string();
    assert!(matches!(err, ShardIndexError::Io(_)), "{msg}");
    assert!(
        msg.contains(path.to_str().unwrap()),
        "must name the shard: {msg}"
    );
    assert!(msg.contains("record 2"), "must name the record: {msg}");
    assert!(msg.contains("not GP"), "must name the field: {msg}");
    assert!(
        msg.contains("--hard-calls probability"),
        "must name the rule: {msg}"
    );

    ShardIndex::build(
        &handle(&path),
        1000,
        &VcfDecodeOptions::default(),
        Some(HardCallChoice::File),
    )
    .expect("every record carries GT, so file reads the same shard");
}

/// A record the split policy drops entirely yields no row, so it needs no field.
#[test]
fn a_record_the_policy_drops_is_not_checked_for_the_field() {
    let dir = TempDir::new().unwrap();
    let body = "chr1\t100\t.\tA\tG\t.\t.\t.\tGT:GP\t0/1:0,1,0\t0/0:1,0,0\n\
                GL000191.1\t5\t.\tA\tG\t.\t.\t.\tGT\t0/1\t0/0\n";
    let path = write_with_formats(dir.path(), "decoy.vcf", GT_GP_FORMATS, body);
    let options = VcfDecodeOptions {
        unknown_contig: UnknownContigPolicy::Skip,
        ..Default::default()
    };

    let index = ShardIndex::build(&handle(&path), 1000, &options, Some(PROBABILITY)).unwrap();
    assert_eq!(index.emitted_rows("chr1"), 1);
}

/// The rule is resolved from the header before a record is read: the shard's
/// second record is out of order, and the refusal is still the missing choice.
#[test]
fn a_header_declaring_probabilities_with_no_choice_is_refused_before_any_record() {
    let dir = TempDir::new().unwrap();
    let body = "chr1\t200\t.\tA\tG\t.\t.\t.\tGT:GP\t0/1:0,1,0\t0/0:1,0,0\n\
                chr1\t100\t.\tA\tG\t.\t.\t.\tGT:GP\t0/1:0,1,0\t0/0:1,0,0\n";
    let path = write_with_formats(dir.path(), "imputed.vcf", GT_GP_FORMATS, body);

    let err = ShardIndex::build(&handle(&path), 1000, &VcfDecodeOptions::default(), None)
        .expect_err("probabilities with no choice must be refused");

    let ShardIndexError::HardCalls(refusal) = &err else {
        panic!("expected the hard-call refusal, got {err}");
    };
    let msg = refusal.to_string();
    assert!(
        msg.starts_with(&format!(
            "{} stores genotype probabilities as well as hard calls",
            path.to_str().unwrap()
        )),
        "{msg}"
    );
    for rule in [
        "--hard-calls file",
        "--hard-calls probability",
        "--hard-calls dosage",
    ] {
        assert!(msg.contains(rule), "must list {rule}: {msg}");
    }
}

/// The fingerprint covers the hard-call choice, so a sidecar is reused only by
/// a run whose pass already checked every record for the same field.
#[test]
fn a_hard_call_choice_change_forces_a_rebuild() {
    let dir = TempDir::new().unwrap();
    let body = "chr1\t100\t.\tA\tG\t.\t.\t.\tGT:GP\t0/1:0,1,0\t0/0:1,0,0\n";
    let path = write_with_formats(dir.path(), "imputed.vcf", GT_GP_FORMATS, body);
    let storage = LocalStorageBackend::new();
    let sidecar = sidecar_uri_for(path.to_str().unwrap());
    let options = VcfDecodeOptions::default();

    ShardIndex::build(&handle(&path), 2, &options, Some(HardCallChoice::File))
        .unwrap()
        .store(&storage, &sidecar)
        .unwrap();

    let load = |choice| {
        ShardIndex::load(&storage, &sidecar, &handle(&path), 2, &options, choice)
            .unwrap()
            .is_some()
    };
    assert!(!load(Some(PROBABILITY)), "another rule must rebuild");
    assert!(load(Some(HardCallChoice::File)), "the same rule must hit");
    assert!(
        load(None),
        "no choice proceeds only as file, so it hits too"
    );
}

/// A sidecar written by a version-2 build carries no header facts, so it
/// cannot resolve a rule. A warm plan must reject it rather than read it, index
/// the shard again, and leave a valid version-3 sidecar in its place.
#[test]
fn a_version_two_sidecar_is_rejected_rebuilt_and_replaced_by_version_three() {
    let dir = TempDir::new().unwrap();
    let body: String = (1..=4).map(|i| row("chr1", i * 100, "G")).collect();
    let path = write_text(dir.path(), "a.vcf", &body);
    let storage = LocalStorageBackend::new();
    let sidecar = sidecar_uri_for(path.to_str().unwrap());

    // The version-2 shape: this crate's sidecar without `declared`, at format
    // version 2, under the version-2 digest of the default decode policy.
    let mut v2 = serde_json::to_value(build(&path, 1000)).unwrap();
    v2.as_object_mut().unwrap().remove("declared");
    v2["fingerprint"]["format_version"] = serde_json::json!(2);
    v2["fingerprint"]["policy"] = serde_json::json!("1811ec80b057c665");
    storage
        .write_file(&sidecar, serde_json::to_vec(&v2).unwrap())
        .unwrap();

    let options = VcfDecodeOptions::default();
    assert!(
        ShardIndex::load(&storage, &sidecar, &handle(&path), 1000, &options, None)
            .unwrap()
            .is_none(),
        "a version-2 sidecar must not be reused"
    );

    let plan = VcfIngestPlan::build(
        path.to_str().unwrap(),
        &VcfPlanOptions::default(), // SidecarPolicy::Auto, stride 1000
        &(Arc::new(LocalStorageBackend::new()) as Arc<dyn StorageBackend>),
    )
    .expect("the warm plan must rebuild the index");
    assert_eq!(plan.rows_per_chrom("chr1"), 4);

    let rewritten: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
    assert_eq!(
        rewritten["fingerprint"]["format_version"],
        SIDECAR_FORMAT_VERSION
    );
    assert_eq!(
        rewritten["declared"],
        serde_json::json!({ "gt": true, "gp": false, "ds": null })
    );
    assert!(
        ShardIndex::load(&storage, &sidecar, &handle(&path), 1000, &options, None)
            .unwrap()
            .is_some(),
        "the rewritten sidecar must be reusable"
    );
}

/// The serialized sidecar shape, pinned to a literal.
///
/// Every other test here is *differential*: it builds an index, asks it a
/// question, and checks the answer. A rename of a serialized field, a
/// re-nesting, or a change of a leaf's JSON type passes all of them, because
/// serde writes and reads the new shape consistently within one build. What that
/// silently breaks is a sidecar written by an *older* build, and the only guard
/// against reading one of those as current is [`SIDECAR_FORMAT_VERSION`] — a
/// constant a person has to remember to bump.
///
/// This test is what makes forgetting it impossible: any change to the on-disk
/// shape fails here, and the failure is the reminder. It is therefore expected
/// to be edited in the same commit that bumps the version, and never otherwise.
///
/// Two leaves are environment-dependent and are redacted rather than pinned: the
/// `uri` carries a `TempDir` path, and `version_tag` is the fixture's mtime.
/// Both are asserted to be *present and of the right shape* below, which is the
/// part that could regress.
#[test]
fn the_serialized_sidecar_shape_is_pinned_to_a_literal() {
    let dir = TempDir::new().unwrap();
    // Three records, four emitted rows: the middle site is multiallelic, so at
    // stride 2 the second anchor lands *inside* it and `alt_to_skip` is 1. A
    // single-ALT fixture would pin that field at its zero value and prove
    // nothing about it.
    let body = format!(
        "{}{}{}",
        row("chr1", 100, "G"),
        row("chr1", 200, "G,T"),
        row("chr1", 300, "C")
    );
    // One chromosome, so `chroms` has a single key: `HashMap` iteration order is
    // unspecified, and a two-chromosome fixture would make this assertion
    // order-dependent for no extra coverage — `chrom_order` is what carries
    // multi-chromosome meaning and is a `Vec`.
    let path = write_text(dir.path(), "golden.vcf", &body);

    let built = build(&path, 2);
    let mut actual: serde_json::Value =
        serde_json::from_slice(&serde_json::to_vec(&built).expect("index must serialize"))
            .expect("serialized index must be JSON");

    let uri = actual["uri"].take();
    assert_eq!(
        uri.as_str(),
        Some(path.to_str().unwrap()),
        "the sidecar must record the shard it describes"
    );
    let version_tag = actual["fingerprint"]["version_tag"].take();
    let version_tag = version_tag
        .as_str()
        .expect("a local shard's version tag must be a string, not null");
    assert!(
        version_tag.starts_with("mtime:"),
        "a local version tag is an mtime, got {version_tag}"
    );

    let expected = serde_json::json!({
        "uri": null,
        "format": "vcf",
        "stride": 2,
        "sample_ids": ["s1", "s2"],
        "chroms": {
            "chr1": {
                "anchors": [
                    { "virtual_position": 134, "lines_to_skip": 0, "alt_to_skip": 0 },
                    { "virtual_position": 166, "lines_to_skip": 0, "alt_to_skip": 1 },
                ],
                "emitted_rows": 4,
                "min_pos": 100,
                "max_pos": 300,
            }
        },
        "chrom_order": ["chr1"],
        "skipped": { "not_first_alt": 0, "symbolic_alt": 0, "unknown_contig": 0 },
        // Version 3 added this: the header facts a warm run resolves the
        // hard-call rule from without reading the header.
        "declared": { "gt": true, "gp": false, "ds": null },
        "fingerprint": {
            "size_bytes": 232,
            "version_tag": null,
            "format_version": 3,
            // The same literal as
            // `the_default_decode_policy_fingerprint_is_pinned_to_a_literal` in
            // `semantics_test.rs`. Duplicated on purpose: the digest is part of
            // the on-disk shape, so a change to the canonical string must fail
            // here too, not only there.
            "policy": "693381313e4b96b5",
            // Version 2 added this. Every format shares `SIDECAR_EXTENSION`, so
            // without a tag inside the file a renamed BGEN sidecar could be
            // deserialized as a VCF one: the anchor fields have compatible JSON
            // types, so serde would accept it and the run would seek to
            // arithmetically valid offsets in the wrong places.
            "format_tag": "vcf",
        },
    });

    assert_eq!(
        actual, expected,
        "the sidecar's serialized shape changed: bump SIDECAR_FORMAT_VERSION (currently {}) \
         in the same commit, or revert the shape change",
        SIDECAR_FORMAT_VERSION
    );
}
