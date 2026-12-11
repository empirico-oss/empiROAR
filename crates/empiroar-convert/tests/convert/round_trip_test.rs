//! PLINK -> ROAR -> VCF -> ROAR, asserted against a hand-computed oracle.
//!
//! # Why this test exists in the shape it does
//!
//! The obvious round-trip assertions are worthless here, because this pipeline
//! can conceal a total genotype inversion from every one of them. Minor-allele
//! encoding *recomputes* `encoded_allele_flip` from the allele counts on each
//! ingest, so if the export half forgot to undo the storage orientation
//! (`DatasetGenotypeCoding::alt_coded_for_analysis`), re-ingesting the inverted
//! VCF simply re-derives a consistent-looking dataset: the stored genotype blobs
//! come back byte-identical and `VCF_1 == VCF_2` also holds, while every call in
//! the affected rows is `2 - truth`. Verified by experiment, not assumed —
//! commenting that call out leaves the `genotypes` column bit-identical.
//!
//! So the load-bearing assertions here are the ones that step outside the loop:
//!
//! 1. A **literal GT table** for all three variants, hand-computed from the
//!    `.bed` bytes below. This is what actually catches the inversion.
//! 2. A literal `encoded_allele_flip` per row. Under the sabotage above, this is
//!    the one column that *does* diverge between the two datasets, because the
//!    second ingest recomputes it from inverted counts.
//!
//! Row `chr1:1100` is the load-bearing one: it is the only ALT-major site, so it
//! is the only row whose storage orientation is flipped and therefore the only
//! row an export bug can invert. A fixture without such a row passes while
//! completely broken — which is why `write_mini_plink`'s 2-sample fixture is not
//! reused here.
//!
//! Timings for the three legs are printed (visible under `cargo test -- --nocapture`),
//! deliberately as a report and not a gate: this is a 3-variant fixture, so any
//! threshold would measure process startup and CI noise rather than throughput.

use std::fs::{self, File};
use std::io::Write;
use std::time::{Duration, Instant};

use arrow::array::{BooleanArray, StringArray, UInt32Array};
use arrow::record_batch::RecordBatch;
use empiroar::cli::args::{ConvertArgs, InputFormat, OutputFormat};
use empiroar::cli::commands::convert_config_from_args;
use empiroar_convert::run_convert;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::parquet_utils::parse_parquet_dataset_metadata;
use empiroar_storage::WriteMode;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use tempfile::TempDir;

use empiroar::cli::{Source, Sourced};

/// An explicit-tier resolved thread budget (the mappings take the resolved
/// `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

/// 4 samples x 3 variants, written by hand so the expected GT table below is
/// derivable from the bytes rather than from a previous run of this code.
///
/// `.bed` packs 2 bits per sample, sample `i` in bits `2i..2i+1`, and PLINK's
/// codes are `0b00` hom-A1, `0b01` missing, `0b10` het, `0b11` hom-A2. With
/// A1 = ALT and A2 = REF (the default no-reference orientation), per variant:
///
/// | pos  | byte | IND1..IND4 codes    | true calls            | ALT count | flip  |
/// |------|------|---------------------|-----------------------|-----------|-------|
/// | 1000 | 0xFB | 11 10 11 11 (LSB=1) | hom-REF het hom-REF hom-REF | 1 of 8 | false |
/// | 1100 | 0xE0 | 00 00 10 11         | hom-ALT hom-ALT het hom-REF | 5 of 8 | true  |
/// | 1200 | 0xE4 | 00 01 10 11         | hom-ALT missing het hom-REF | 3 of 6 | false |
///
/// Only 1100 is ALT-major, so only 1100 is stored flipped. 1200 is an exact
/// 3-vs-3 tie, which pins the tie-break to "not flipped".
///
/// The BIM ids are spelled `chrom:pos:A2:A1` (= `chrom:pos:REF:ALT`) on purpose:
/// VCF ingest always rewrites `genetic_entity_id` to that canonical form, so
/// spelling it that way up front is what lets leg 1 and leg 3 ids compare equal
/// instead of forcing the test to special-case the id column.
fn write_mini_triplet(dir: &TempDir) -> (String, String, String) {
    let bed = dir.path().join("mini.bed");
    let bim = dir.path().join("mini.bim");
    let fam = dir.path().join("mini.fam");

    let mut bim_file = File::create(&bim).unwrap();
    for (pos, a1, a2) in [(1000, "A", "G"), (1100, "C", "T"), (1200, "G", "A")] {
        writeln!(bim_file, "chr1\tchr1:{pos}:{a2}:{a1}\t0\t{pos}\t{a1}\t{a2}").unwrap();
    }

    let mut fam_file = File::create(&fam).unwrap();
    for i in 1..=4 {
        writeln!(fam_file, "FAM1\tIND{i}\t0\t0\t0\t-9").unwrap();
    }

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(&[0xFB, 0xE0, 0xE4]).unwrap();

    (
        bed.to_str().unwrap().to_string(),
        bim.to_str().unwrap().to_string(),
        fam.to_str().unwrap().to_string(),
    )
}

/// Concatenate every part file of a dataset in `file_mappings` order.
fn read_dataset(path: &str) -> Vec<RecordBatch> {
    let repo = ParquetGenotypeRepository::new(path).expect("open dataset");
    repo.metadata
        .file_mappings
        .iter()
        .flat_map(|mapping| {
            let file =
                File::open(repo.resolve_file_path(&mapping.file_path)).expect("open parquet");
            ParquetRecordBatchReaderBuilder::try_new(file)
                .expect("builder")
                .build()
                .expect("reader")
                .map(|batch| batch.expect("batch"))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The row-identity columns plus both orientation flags, as comparable strings.
/// The `genotypes` blob is compared separately: it is the column the sabotage
/// experiment showed to be *blind* to an inversion, so it must never be the only
/// thing a round-trip asserts.
fn row_summaries(batches: &[RecordBatch]) -> Vec<String> {
    let mut rows = Vec::new();
    for batch in batches {
        let col = |name: &str| batch.column_by_name(name).expect("column").clone();
        let chrom = col("chrom");
        let chrom = chrom.as_any().downcast_ref::<StringArray>().unwrap();
        let pos = col("pos");
        let pos = pos.as_any().downcast_ref::<UInt32Array>().unwrap();
        let id = col("genetic_entity_id");
        let id = id.as_any().downcast_ref::<StringArray>().unwrap();
        let ref_allele = col("ref");
        let ref_allele = ref_allele.as_any().downcast_ref::<StringArray>().unwrap();
        let alt = col("alt");
        let alt = alt.as_any().downcast_ref::<StringArray>().unwrap();
        let is_alt = col("encoded_allele_is_alt");
        let is_alt = is_alt.as_any().downcast_ref::<BooleanArray>().unwrap();
        let flip = col("encoded_allele_flip");
        let flip = flip.as_any().downcast_ref::<BooleanArray>().unwrap();
        for i in 0..batch.num_rows() {
            rows.push(format!(
                "{}\t{}\t{}\t{}\t{}\tis_alt={}\tflip={}",
                chrom.value(i),
                pos.value(i),
                id.value(i),
                ref_allele.value(i),
                alt.value(i),
                is_alt.value(i),
                flip.value(i),
            ));
        }
    }
    rows
}

/// Just the `encoded_allele_flip` column, so it can be asserted against a
/// literal rather than only against the other dataset.
fn flips(batches: &[RecordBatch]) -> Vec<bool> {
    batches
        .iter()
        .flat_map(|batch| {
            let flip = batch
                .column_by_name("encoded_allele_flip")
                .expect("flip column")
                .clone();
            let flip = flip.as_any().downcast_ref::<BooleanArray>().unwrap();
            (0..batch.num_rows())
                .map(|i| flip.value(i))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The serialized genotype blobs, in row order.
fn genotype_blobs(batches: &[RecordBatch]) -> Vec<Vec<u8>> {
    batches
        .iter()
        .flat_map(|batch| {
            let col = batch
                .column_by_name("genotypes")
                .expect("genotypes column")
                .clone();
            let col = col
                .as_any()
                .downcast_ref::<arrow::array::BinaryArray>()
                .expect("genotypes is binary");
            (0..batch.num_rows())
                .map(|i| col.value(i).to_vec())
                .collect::<Vec<_>>()
        })
        .collect()
}

fn base_args(tmp: &TempDir, output: &str) -> ConvertArgs {
    let mut args = ConvertArgs::for_plink_bed_triplet(output, "b", "i", "f");
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;
    args
}

fn timed(label: &str, run: impl FnOnce()) -> Duration {
    let started = Instant::now();
    run();
    let elapsed = started.elapsed();
    println!("[round-trip timing] {label}: {:.3?}", elapsed);
    elapsed
}

#[test]
fn plink_to_roar_to_vcf_to_roar_preserves_every_genotype() {
    let tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = write_mini_triplet(&tmp);

    let roar_a = tmp.path().join("a.roar").to_str().unwrap().to_string();
    let vcf = tmp
        .path()
        .join("round_trip.vcf")
        .to_str()
        .unwrap()
        .to_string();
    let roar_b = tmp.path().join("b.roar").to_str().unwrap().to_string();

    // Leg 1: PLINK -> ROAR.
    let leg1 = timed("leg 1 plink->roar", || {
        let mut args = base_args(&tmp, &roar_a);
        args.bed = Some(bed.clone());
        args.bim = Some(bim.clone());
        args.fam = Some(fam.clone());
        let config = convert_config_from_args(args, &budget(1)).expect("leg 1 config");
        run_convert(config).expect("leg 1 plink -> roar");
    });

    // Leg 2: ROAR -> VCF. Every `--vcf-*` knob is left at its default, because
    // `reject_vcf_flags` refuses a non-default one outside the ingest mode.
    let leg2 = timed("leg 2 roar->vcf", || {
        let mut args = base_args(&tmp, &vcf);
        args.to = OutputFormat::Vcf;
        args.from = InputFormat::Roar;
        args.bed = None;
        args.bim = None;
        args.fam = None;
        args.input = Some(roar_a.clone());
        let config = convert_config_from_args(args, &budget(1)).expect("leg 2 config");
        run_convert(config).expect("leg 2 roar -> vcf");
    });

    // Leg 3: VCF -> ROAR.
    let leg3 = timed("leg 3 vcf->roar", || {
        let mut args = base_args(&tmp, &roar_b);
        args.from = InputFormat::Vcf;
        args.bed = None;
        args.bim = None;
        args.fam = None;
        args.vcf = Some(vcf.clone());
        let config = convert_config_from_args(args, &budget(1)).expect("leg 3 config");
        run_convert(config).expect("leg 3 vcf -> roar");
    });

    println!("[round-trip timing] total: {:.3?}", leg1 + leg2 + leg3);

    // ---- The VCF itself: the assertion that actually has teeth. ----
    let text = fs::read_to_string(&vcf).expect("read exported vcf");
    assert!(text.contains("##fileformat=VCFv4.2"), "{text}");
    assert!(text.contains("##contig=<ID=chr1>"), "{text}");
    assert!(
        text.contains(r#"##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">"#),
        "GT must be declared with a real description: {text}"
    );

    let chrom_line = text
        .lines()
        .find(|line| line.starts_with("#CHROM"))
        .expect("#CHROM line");
    assert_eq!(
        chrom_line.split('\t').skip(9).collect::<Vec<_>>(),
        vec!["IND1", "IND2", "IND3", "IND4"],
        "FAM order must reach the VCF sample columns unpermuted"
    );

    let records: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
    // Hand-computed from the `.bed` bytes in `write_mini_triplet`. Row 1100 is
    // the one an orientation bug inverts: dropping `alt_coded_for_analysis`
    // turns it into `0/0 0/0 0/1 1/1`, which is why it is spelled out here.
    let expected = [
        "chr1\t1000\tchr1:1000:G:A\tG\tA\t.\t.\t.\tGT\t0/0\t0/1\t0/0\t0/0",
        "chr1\t1100\tchr1:1100:T:C\tT\tC\t.\t.\t.\tGT\t1/1\t1/1\t0/1\t0/0",
        "chr1\t1200\tchr1:1200:A:G\tA\tG\t.\t.\t.\tGT\t1/1\t./.\t0/1\t0/0",
    ];
    assert_eq!(records, expected, "exported VCF records");

    // ---- The two datasets. ----
    let a = read_dataset(&roar_a);
    let b = read_dataset(&roar_b);

    let (rows_a, rows_b) = (row_summaries(&a), row_summaries(&b));
    assert_eq!(rows_a.len(), 3, "leg 1 wrote 3 rows");
    assert_eq!(
        rows_a, rows_b,
        "identity and orientation columns must match"
    );
    assert_eq!(
        genotype_blobs(&a),
        genotype_blobs(&b),
        "serialized genotype bitmaps must match"
    );

    // Literal, not just cross-dataset: a wrong-but-consistent pair would satisfy
    // the equality above. `true` at 1100 is what says the ALT-major site really
    // was stored flipped and really was unflipped again on export.
    assert_eq!(flips(&a), vec![false, true, false], "leg 1 flip column");
    assert_eq!(flips(&b), vec![false, true, false], "leg 3 flip column");

    // ---- Dataset metadata. ----
    let meta = |path: &str| {
        let bytes = fs::read(std::path::Path::new(path).join("metadata.json")).unwrap();
        // Local fixture: the local backend satisfies the inference contract.
        parse_parquet_dataset_metadata(bytes, path, &empiroar_storage::LocalStorageBackend::new())
            .unwrap()
    };
    let (meta_a, meta_b) = (meta(&roar_a), meta(&roar_b));
    assert_eq!(meta_a.sample_ids, vec!["IND1", "IND2", "IND3", "IND4"]);
    assert_eq!(meta_b.sample_ids, meta_a.sample_ids);
    assert_eq!(meta_a.total_entity_count, 3);
    assert_eq!(meta_b.total_entity_count, 3);
    assert_eq!(meta_a.total_sample_count, 4);
    assert_eq!(meta_b.total_sample_count, 4);
    assert_eq!(meta_a.roar_format_version, meta_b.roar_format_version);
    // Both sides are minor-encoded, which is what makes the storage tier mean the
    // same thing whatever the input format was.
    assert!(meta_a.minor_allele_encoded);
    assert!(meta_b.minor_allele_encoded);
    // No `--reference` on any leg, so no FASTA informed either dataset. This is
    // the flag that a `--reference` supplied without `--vcf-reference-check`
    // must *not* set.
    assert!(!meta_a.reference_used);
    assert!(!meta_b.reference_used);
    // The one field that legitimately differs, asserted rather than skipped so a
    // future change to either default is a test failure and not a surprise.
    assert_eq!(meta_a.description, "Converted from PLINK files");
    assert_eq!(meta_b.description, "Converted from VCF/BCF input");
}
