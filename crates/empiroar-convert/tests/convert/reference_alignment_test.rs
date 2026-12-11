//! Reference-aware PLINK convert: alignment columns, conversion report, round-trip.

use std::fs::{self, File};
use std::io::Write;

use arrow::array::{BooleanArray, StringArray, UInt32Array};
use empiroar::cli::args::{ConvertArgs, InputFormat};
use empiroar::cli::commands::{
    convert_config_from_args, execute_plink_conversion, execute_roar_conversion,
};
use empiroar_convert::convert::SKIPPED_VARIANTS_SAMPLE_LIMIT;
use empiroar_convert::convert::{AlignmentStatus, ConversionReportMetadata, SkipReason};
use empiroar_convert::optimize_layout::LayoutOptimization;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, VariantOrientation};
use empiroar_core::variant_id::extract_position;
use empiroar_core::{BimRefAllele, ReferenceUnalignedVariants};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::parquet_utils;
use empiroar_genotype_io::plink_export::{PlinkExportConfig, PlinkExporter};
use empiroar_identity::sample_utils::SampleSet;
use empiroar_storage::WriteMode;
use empiroar_variant_ops::variant_qc::{calculate_variant_qc_metrics, VariantQCMetrics};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use tempfile::TempDir;

use empiroar::cli::{Source, Sourced};

/// An explicit-tier resolved thread budget (the mappings take the resolved
/// `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

fn calculate_decoded_variant_qc_metrics(
    genotype: &ETXRoaringGenotype,
    sample_set: &SampleSet,
    encoded_allele_is_alt: bool,
    hwe_enabled: bool,
    minor_allele_encoded: bool,
    master_n_samples: u32,
) -> VariantQCMetrics {
    let mut raw = genotype.clone();
    VariantOrientation::from_parquet_columns(encoded_allele_is_alt, genotype.encoded_allele_flip())
        .apply_to_genotype(&mut raw);
    let decoded = DatasetGenotypeCoding::from_metadata(minor_allele_encoded)
        .into_alt_coded_for_analysis(raw, master_n_samples)
        .expect("valid oriented test genotype");
    calculate_variant_qc_metrics(&decoded, sample_set, hwe_enabled)
}

fn write_reference_fasta(dir: &TempDir) -> std::path::PathBuf {
    let fasta_path = dir.path().join("ref.fa");
    let mut fasta = File::create(&fasta_path).unwrap();
    writeln!(fasta, ">1").unwrap();
    writeln!(fasta, "ACGTACGTACGTACGTACGT").unwrap();
    let fai_path = dir.path().join("ref.fa.fai");
    let mut fai = File::create(&fai_path).unwrap();
    writeln!(fai, "1\t20\t3\t20\t21").unwrap();
    fasta_path
}

fn write_plink_triplet(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let bed = dir.path().join("t.bed");
    let bim = dir.path().join("t.bim");
    let fam = dir.path().join("t.fam");

    let mut bim_file = File::create(&bim).unwrap();
    // pos 2 ref=C; A1=T (ALT) -> Aligned
    writeln!(bim_file, "1\tv1:2:T:C\t0\t2\tT\tC").unwrap();
    // pos 3 ref=G; A1=C A2=A -> Mismatch
    writeln!(bim_file, "1\tv2:3:C:A\t0\t3\tC\tA").unwrap();
    // pos 4 ref=T; A1=A A2=T -> palindromic but oriented by reference (ref=T=A2)
    // => Aligned (REF=T, ALT=A), id stable.
    writeln!(bim_file, "1\tv3:4:A:T\t0\t4\tA\tT").unwrap();

    let mut fam_file = File::create(&fam).unwrap();
    writeln!(fam_file, "0\tS1\t0\t0\t0\t-9").unwrap();

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    for code in [0b00u8, 0b00u8, 0b00u8] {
        bed_file.write_all(&[code]).unwrap();
    }
    (bed, bim, fam)
}

fn write_swapped_plink_triplet(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let bed = dir.path().join("swapped.bed");
    let bim = dir.path().join("swapped.bim");
    let fam = dir.path().join("swapped.fam");

    let mut bim_file = File::create(&bim).unwrap();
    // pos 5 ref=A; A1=A matches reference -> Swapped (encoded_allele_is_alt=false)
    writeln!(bim_file, "1\tv1:5:A:G\t0\t5\tA\tG").unwrap();

    let mut fam_file = File::create(&fam).unwrap();
    writeln!(fam_file, "0\tS1\t0\t0\t0\t-9").unwrap();

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(&[0b00u8]).unwrap();
    (bed, bim, fam)
}

fn write_all_a_reference_fasta(dir: &TempDir, length: usize) -> std::path::PathBuf {
    let fasta_path = dir.path().join("all_a.fa");
    let mut fasta = File::create(&fasta_path).unwrap();
    writeln!(fasta, ">1").unwrap();
    write!(fasta, "{}", "A".repeat(length)).unwrap();
    let fai_path = dir.path().join("all_a.fa.fai");
    let mut fai = File::create(&fai_path).unwrap();
    // >1\n is 3 bytes; one line of `length` bases plus newline
    let offset = 3u64;
    let line_width = length as u32 + 1;
    writeln!(fai, "1\t{length}\t{offset}\t{length}\t{line_width}").unwrap();
    fasta_path
}

fn write_indel_reference_fasta(dir: &TempDir) -> std::path::PathBuf {
    let fasta_path = dir.path().join("indel_ref.fa");
    let mut fasta = File::create(&fasta_path).unwrap();
    writeln!(fasta, ">1").unwrap();
    // pos 10-11 = GA; pos 10 alone = G for A2 match
    writeln!(fasta, "ACGTACGTTGACCCCCCCCC").unwrap();
    let fai_path = dir.path().join("indel_ref.fa.fai");
    let mut fai = File::create(&fai_path).unwrap();
    writeln!(fai, "1\t20\t3\t20\t21").unwrap();
    fasta_path
}

fn write_indel_plink_triplet(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let bed = dir.path().join("indel.bed");
    let bim = dir.path().join("indel.bim");
    let fam = dir.path().join("indel.fam");

    let mut bim_file = File::create(&bim).unwrap();
    writeln!(bim_file, "1\tv_indel:10:GA:G\t0\t10\tGA\tG").unwrap();

    let mut fam_file = File::create(&fam).unwrap();
    writeln!(fam_file, "0\tS1\t0\t0\t0\t-9").unwrap();

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(&[0b00u8]).unwrap();
    (bed, bim, fam)
}

/// Reference whose base at pos 1 is `C`, followed by a non-T run so that no
/// multi-base span starting at pos 1 equals an inserted `CT`/`CTT` allele. Only
/// the single-base `C` matches the reference, so co-located insertions orient
/// unambiguously (REF=C, ALT=CT / ALT=CTT) instead of colliding.
fn write_colocated_insertion_reference_fasta(dir: &TempDir) -> std::path::PathBuf {
    let fasta_path = dir.path().join("colocated_ins_ref.fa");
    let mut fasta = File::create(&fasta_path).unwrap();
    writeln!(fasta, ">1").unwrap();
    writeln!(fasta, "CAAAAAAAAAAAAAAAAAAA").unwrap();
    let fai_path = dir.path().join("colocated_ins_ref.fa.fai");
    let mut fai = File::create(&fai_path).unwrap();
    writeln!(fai, "1\t20\t3\t20\t21").unwrap();
    fasta_path
}

/// Two co-located insertions at pos 1: `C -> CT` and `C -> CTT`. This is the
/// production shape of a reported bug (`chr21:5031125` poly-T region): before
/// the fix, the length-anchor tie-break collapsed both to a single duplicate
/// `genetic_entity_id`. The BIM lists both rows at the same coordinate.
fn write_colocated_insertion_plink_triplet(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let bed = dir.path().join("colocated_ins.bed");
    let bim = dir.path().join("colocated_ins.bim");
    let fam = dir.path().join("colocated_ins.fam");

    let mut bim_file = File::create(&bim).unwrap();
    writeln!(bim_file, "1\tv_ins1:1:C:CT\t0\t1\tCT\tC").unwrap();
    writeln!(bim_file, "1\tv_ins2:1:C:CTT\t0\t1\tCTT\tC").unwrap();

    let mut fam_file = File::create(&fam).unwrap();
    writeln!(fam_file, "0\tS1\t0\t0\t0\t-9").unwrap();

    write_plink_bed_one_sample(&bed, 2);
    (bed, bim, fam)
}

fn write_plink_bed_one_sample(path: &std::path::Path, variant_count: usize) {
    let mut bed = File::create(path).unwrap();
    bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    let bytes_per_variant = 1usize;
    bed.write_all(&vec![0u8; variant_count * bytes_per_variant])
        .unwrap();
}

fn write_high_skip_plink_triplet(
    dir: &TempDir,
    skip_variant_count: usize,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let bed = dir.path().join("high_skip.bed");
    let bim = dir.path().join("high_skip.bim");
    let fam = dir.path().join("high_skip.fam");

    let mut bim_file = File::create(&bim).unwrap();
    for pos in 1..=skip_variant_count {
        // Against an all-A reference: G/T is non-palindromic and neither allele matches.
        writeln!(bim_file, "1\tv{pos}:{pos}:G:T\t0\t{pos}\tG\tT").unwrap();
    }

    let mut fam_file = File::create(&fam).unwrap();
    writeln!(fam_file, "0\tS1\t0\t0\t0\t-9").unwrap();

    write_plink_bed_one_sample(&bed, skip_variant_count);
    (bed, bim, fam)
}

fn set_plink_genotype(variant_bytes: &mut [u8], sample_idx: usize, code: u8) {
    let byte_idx = sample_idx / 4;
    let bit_offset = (sample_idx % 4) * 2;
    variant_bytes[byte_idx] =
        (variant_bytes[byte_idx] & !(0b11 << bit_offset)) | (code << bit_offset);
}

/// PLINK variants whose A1/A2 already match the reference (`A1=ALT`, `A2=REF`).
fn write_reference_aligned_plink_triplet(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    const SAMPLE_COUNT: usize = 8;
    const VARIANT_COUNT: usize = 3;
    let bytes_per_variant = SAMPLE_COUNT.div_ceil(4);

    let bed = dir.path().join("qc_preserve.bed");
    let bim = dir.path().join("qc_preserve.bim");
    let fam = dir.path().join("qc_preserve.fam");

    let mut bim_file = File::create(&bim).unwrap();
    let variants = [(2u32, "T", "C"), (3, "A", "G"), (7, "T", "G")];
    for (pos, a1, a2) in variants {
        writeln!(bim_file, "1\t1:{pos}:{a1}:{a2}\t0\t{pos}\t{a1}\t{a2}").unwrap();
    }

    let mut fam_file = File::create(&fam).unwrap();
    for sample_idx in 0..SAMPLE_COUNT {
        writeln!(fam_file, "0\tsample_{sample_idx}\t0\t0\t0\t-9").unwrap();
    }

    let mut bed_payload = vec![0xFFu8; VARIANT_COUNT * bytes_per_variant];

    for i in 0..3 {
        set_plink_genotype(&mut bed_payload[0..bytes_per_variant], i, 0b10);
    }
    for i in 3..6 {
        set_plink_genotype(&mut bed_payload[0..bytes_per_variant], i, 0b00);
    }
    set_plink_genotype(&mut bed_payload[0..bytes_per_variant], 7, 0b01);

    let v1 = &mut bed_payload[bytes_per_variant..2 * bytes_per_variant];
    for i in 0..2 {
        set_plink_genotype(v1, i, 0b00);
    }
    for i in 2..5 {
        set_plink_genotype(v1, i, 0b10);
    }

    let v2 = &mut bed_payload[2 * bytes_per_variant..3 * bytes_per_variant];
    for i in [0u32, 2, 4, 6] {
        set_plink_genotype(v2, i as usize, 0b10);
    }
    for i in [1u32, 5] {
        set_plink_genotype(v2, i as usize, 0b00);
    }
    set_plink_genotype(v2, 3, 0b01);

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(&bed_payload).unwrap();
    (bed, bim, fam)
}

/// PLINK variants where A1 equals the reference base (`Swapped` with `--reference`).
fn write_reference_swapped_plink_triplet(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    const SAMPLE_COUNT: usize = 12;
    const VARIANT_COUNT: usize = 3;
    let bytes_per_variant = SAMPLE_COUNT.div_ceil(4);

    let bed = dir.path().join("qc_swapped.bed");
    let bim = dir.path().join("qc_swapped.bim");
    let fam = dir.path().join("qc_swapped.fam");

    let mut bim_file = File::create(&bim).unwrap();
    let variants = [(2u32, "C", "T"), (5, "A", "G"), (7, "G", "T")];
    for (pos, a1, a2) in variants {
        writeln!(bim_file, "1\t1:{pos}:{a1}:{a2}\t0\t{pos}\t{a1}\t{a2}").unwrap();
    }

    let mut fam_file = File::create(&fam).unwrap();
    for sample_idx in 0..SAMPLE_COUNT {
        writeln!(fam_file, "0\tsample_{sample_idx}\t0\t0\t0\t-9").unwrap();
    }

    let mut bed_payload = vec![0xFFu8; VARIANT_COUNT * bytes_per_variant];

    for i in 0..3 {
        set_plink_genotype(&mut bed_payload[0..bytes_per_variant], i, 0b10);
    }
    for i in 3..6 {
        set_plink_genotype(&mut bed_payload[0..bytes_per_variant], i, 0b00);
    }
    set_plink_genotype(&mut bed_payload[0..bytes_per_variant], 7, 0b01);
    for i in 8..SAMPLE_COUNT {
        set_plink_genotype(&mut bed_payload[0..bytes_per_variant], i, 0b00);
    }

    let v1 = &mut bed_payload[bytes_per_variant..2 * bytes_per_variant];
    for i in 0..2 {
        set_plink_genotype(v1, i, 0b00);
    }
    for i in 2..5 {
        set_plink_genotype(v1, i, 0b10);
    }
    for i in 8..SAMPLE_COUNT {
        set_plink_genotype(v1, i, 0b00);
    }

    let v2 = &mut bed_payload[2 * bytes_per_variant..3 * bytes_per_variant];
    for i in [0u32, 2, 4, 6] {
        set_plink_genotype(v2, i as usize, 0b10);
    }
    for i in [1u32, 5] {
        set_plink_genotype(v2, i as usize, 0b00);
    }
    set_plink_genotype(v2, 3, 0b01);
    for i in 8..SAMPLE_COUNT {
        set_plink_genotype(v2, i, 0b00);
    }

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(&bed_payload).unwrap();
    (bed, bim, fam)
}

/// A single Mismatch variant (reference base matches neither allele) with a
/// spread of genotypes across 8 samples, so het/hom-alt/MAC are non-trivial.
/// pos 5 ref='A' (from `write_reference_fasta`); alleles G/T match neither, so
/// under `--bim-ref-allele unknown` this is a Mismatch regardless of column order.
fn write_mismatch_plink_triplet(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    const SAMPLE_COUNT: usize = 8;
    let bytes_per_variant = SAMPLE_COUNT.div_ceil(4);

    let bed = dir.path().join("mismatch.bed");
    let bim = dir.path().join("mismatch.bim");
    let fam = dir.path().join("mismatch.fam");

    let mut bim_file = File::create(&bim).unwrap();
    // A1=G (ALT provisionally), A2=T. Reference at pos 5 is 'A' -> Mismatch.
    writeln!(bim_file, "1\tv:5:G:T\t0\t5\tG\tT").unwrap();

    let mut fam_file = File::create(&fam).unwrap();
    for sample_idx in 0..SAMPLE_COUNT {
        writeln!(fam_file, "0\tsample_{sample_idx}\t0\t0\t0\t-9").unwrap();
    }

    // PLINK codes: 0b00 hom-A1, 0b10 het, 0b11 hom-A2, 0b01 missing.
    let mut payload = vec![0u8; bytes_per_variant];
    let codes = [0b00u8, 0b00, 0b10, 0b10, 0b10, 0b11, 0b01, 0b11];
    for (sample_idx, code) in codes.into_iter().enumerate() {
        set_plink_genotype(&mut payload, sample_idx, code);
    }

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(&payload).unwrap();
    (bed, bim, fam)
}

fn run_plink_convert(
    tmp: &TempDir,
    output_dir: &TempDir,
    bed: &std::path::Path,
    bim: &std::path::Path,
    fam: &std::path::Path,
    reference: Option<&std::path::Path>,
) -> String {
    run_plink_convert_with_bim_ref_allele(
        tmp,
        output_dir,
        bed,
        bim,
        fam,
        reference,
        BimRefAllele::Unknown,
    )
}

fn run_plink_convert_with_bim_ref_allele(
    tmp: &TempDir,
    output_dir: &TempDir,
    bed: &std::path::Path,
    bim: &std::path::Path,
    fam: &std::path::Path,
    reference: Option<&std::path::Path>,
    bim_ref_allele: BimRefAllele,
) -> String {
    let output_path = output_dir.path().to_str().unwrap().to_string();
    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.reference = reference.map(|p| p.to_str().unwrap().to_string());
    args.bim_ref_allele = bim_ref_allele;
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("convert");
    output_path
}

fn load_genotypes_by_position(
    repo: &ParquetGenotypeRepository,
) -> std::collections::HashMap<u32, ETXRoaringGenotype> {
    let genotypes = repo
        .query()
        .all_variants(100)
        .collect_all()
        .expect("load genotypes");
    genotypes
        .into_iter()
        .map(|g| {
            let pos = extract_position(&g.variant_id)
                .unwrap_or_else(|| panic!("unexpected variant id {}", g.variant_id));
            (pos, g)
        })
        .collect()
}

fn assert_genotypes_and_qc_match_by_position(
    baseline_by_pos: &std::collections::HashMap<u32, ETXRoaringGenotype>,
    reference_by_pos: &std::collections::HashMap<u32, ETXRoaringGenotype>,
    sample_set: &SampleSet,
    minor_allele_encoded: bool,
    master_n_samples: u32,
) {
    assert_eq!(baseline_by_pos.len(), reference_by_pos.len());
    for (pos, baseline_g) in baseline_by_pos {
        let reference_g = reference_by_pos
            .get(pos)
            .unwrap_or_else(|| panic!("reference dataset missing pos {pos}"));
        assert_eq!(baseline_g.hets, reference_g.hets, "pos {pos} hets");
        assert_eq!(
            baseline_g.missings, reference_g.missings,
            "pos {pos} missings"
        );

        let baseline_qc = calculate_decoded_variant_qc_metrics(
            baseline_g,
            sample_set,
            baseline_g.encoded_allele_is_alt(),
            true,
            minor_allele_encoded,
            master_n_samples,
        );
        let reference_qc = calculate_decoded_variant_qc_metrics(
            reference_g,
            sample_set,
            reference_g.encoded_allele_is_alt(),
            true,
            minor_allele_encoded,
            master_n_samples,
        );

        assert_eq!(baseline_qc.n_het, reference_qc.n_het, "pos {pos} n_het");
        assert_eq!(
            baseline_qc.n_hom_alt, reference_qc.n_hom_alt,
            "pos {pos} n_hom_alt"
        );
        assert_eq!(
            baseline_qc.n_hom_ref, reference_qc.n_hom_ref,
            "pos {pos} n_hom_ref"
        );
        assert_eq!(
            baseline_qc.n_missing, reference_qc.n_missing,
            "pos {pos} n_missing"
        );
        assert_eq!(baseline_qc.ac, reference_qc.ac, "pos {pos} ac");
        assert_eq!(baseline_qc.mac, reference_qc.mac, "pos {pos} mac");
        assert!(
            (baseline_qc.maf - reference_qc.maf).abs() < 1e-12,
            "pos {pos} maf"
        );
        assert!(
            (baseline_qc.aaf - reference_qc.aaf).abs() < 1e-12,
            "pos {pos} aaf"
        );
        assert_eq!(
            baseline_qc.hwe_pvalue.is_some(),
            reference_qc.hwe_pvalue.is_some(),
            "pos {pos} hwe availability"
        );
        if let (Some(b), Some(a)) = (baseline_qc.hwe_pvalue, reference_qc.hwe_pvalue) {
            assert!((b - a).abs() < 1e-12, "pos {pos} hwe_pvalue");
        }
    }
}

/// Swapped reference alignment relabels REF/ALT; biological calls (het/missing/MAC) must match.
fn assert_biological_qc_match_by_position(
    baseline_by_pos: &std::collections::HashMap<u32, ETXRoaringGenotype>,
    reference_by_pos: &std::collections::HashMap<u32, ETXRoaringGenotype>,
    sample_set: &SampleSet,
    minor_allele_encoded: bool,
) {
    let master_n_samples = sample_set.samples.maximum().map(|i| i + 1).unwrap_or(0);
    assert_eq!(baseline_by_pos.len(), reference_by_pos.len());
    for (pos, baseline_g) in baseline_by_pos {
        let reference_g = reference_by_pos
            .get(pos)
            .unwrap_or_else(|| panic!("reference dataset missing pos {pos}"));
        assert_eq!(baseline_g.hets, reference_g.hets, "pos {pos} hets");
        assert_eq!(
            baseline_g.missings, reference_g.missings,
            "pos {pos} missings"
        );

        let baseline_qc = calculate_decoded_variant_qc_metrics(
            baseline_g,
            sample_set,
            baseline_g.encoded_allele_is_alt(),
            true,
            minor_allele_encoded,
            master_n_samples,
        );
        let reference_qc = calculate_decoded_variant_qc_metrics(
            reference_g,
            sample_set,
            reference_g.encoded_allele_is_alt(),
            true,
            minor_allele_encoded,
            master_n_samples,
        );

        assert_eq!(baseline_qc.n_het, reference_qc.n_het, "pos {pos} n_het");
        assert_eq!(
            baseline_qc.n_missing, reference_qc.n_missing,
            "pos {pos} n_missing"
        );
        assert_eq!(
            baseline_qc.n_not_missing, reference_qc.n_not_missing,
            "pos {pos} n_not_missing"
        );
        assert_eq!(
            baseline_qc.mac, reference_qc.mac,
            "pos {pos} biological MAC"
        );
    }
}

fn read_first_parquet_batch(output_path: &str) -> arrow::record_batch::RecordBatch {
    let repo = ParquetGenotypeRepository::new(output_path).expect("open roar");
    let mapping = &repo.metadata.file_mappings[0];
    let parquet_path = repo.resolve_file_path(&mapping.file_path);
    let file = File::open(&parquet_path).expect("open parquet");
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("reader")
        .build()
        .expect("build reader");
    reader
        .into_iter()
        .next()
        .expect("one batch")
        .expect("batch ok")
}

#[derive(Debug, Clone)]
struct ParquetVariantMetadata {
    pos: u32,
    id: String,
    ref_allele: String,
    alt_allele: String,
    encoded_allele_is_alt: bool,
}

fn read_reference_used(dataset_path: &std::path::Path) -> bool {
    parquet_utils::read_existing_metadata(dataset_path.to_str().expect("utf8 dataset path"))
        .unwrap_or_else(|e| panic!("read metadata.json: {e}"))
        .expect("metadata.json should exist")
        .reference_used
}

fn assert_new_roar_schema_columns(batch: &arrow::record_batch::RecordBatch) {
    assert!(
        batch.column_by_name("info").is_some(),
        "new schema must include info struct column"
    );
    assert!(
        batch.column_by_name("encoded_allele_is_alt").is_some(),
        "new schema must include encoded_allele_is_alt column"
    );
    assert!(
        batch.column_by_name("encoded_allele_flip").is_some(),
        "new schema must include encoded_allele_flip column"
    );
}

fn read_minor_allele_encoded(dataset_path: &std::path::Path) -> bool {
    parquet_utils::read_existing_metadata(dataset_path.to_str().expect("utf8 dataset path"))
        .unwrap_or_else(|e| panic!("read metadata.json: {e}"))
        .expect("metadata.json should exist")
        .minor_allele_encoded
}

fn load_parquet_metadata_by_position(
    batch: &arrow::record_batch::RecordBatch,
) -> std::collections::HashMap<u32, ParquetVariantMetadata> {
    let pos_col = batch
        .column_by_name("pos")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    let id_col =
        empiroar_genotype_io::parquet_utils::genotype_source::genetic_entity_id_array(batch)
            .unwrap();
    let ref_col = batch
        .column_by_name("ref")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let alt_col = batch
        .column_by_name("alt")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let encoded_col = batch
        .column_by_name("encoded_allele_is_alt")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();

    (0..batch.num_rows())
        .map(|row| {
            let md = ParquetVariantMetadata {
                pos: pos_col.value(row),
                id: id_col.value(row).to_string(),
                ref_allele: ref_col.value(row).to_string(),
                alt_allele: alt_col.value(row).to_string(),
                encoded_allele_is_alt: encoded_col.value(row),
            };
            (md.pos, md)
        })
        .collect()
}

fn assert_swapped_canonical_parquet_metadata(batch: &arrow::record_batch::RecordBatch) {
    let by_pos = load_parquet_metadata_by_position(batch);
    let expected = [
        (2u32, "chr1:2:C:T", "C", "T"),
        (5, "chr1:5:A:G", "A", "G"),
        (7, "chr1:7:G:T", "G", "T"),
    ];
    assert_eq!(by_pos.len(), expected.len(), "unexpected variant count");
    for (pos, id, ref_allele, alt_allele) in expected {
        let md = by_pos
            .get(&pos)
            .unwrap_or_else(|| panic!("missing parquet row for pos {pos}"));
        assert_eq!(md.id, id, "pos {pos} id");
        assert_eq!(md.ref_allele, ref_allele, "pos {pos} ref");
        assert_eq!(md.alt_allele, alt_allele, "pos {pos} alt");
        assert!(
            !md.encoded_allele_is_alt,
            "pos {pos} should have encoded_allele_is_alt=false"
        );
    }
}

struct SwappedConvertFixture {
    baseline_by_pos: std::collections::HashMap<u32, ETXRoaringGenotype>,
    swapped_by_pos: std::collections::HashMap<u32, ETXRoaringGenotype>,
    swapped_batch: arrow::record_batch::RecordBatch,
    minor_allele_encoded: bool,
    sample_set: SampleSet,
}

fn run_swapped_reference_convert_fixture() -> SwappedConvertFixture {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_reference_fasta(&tmp);
    let (bed, bim, fam) = write_reference_swapped_plink_triplet(&tmp);

    let baseline_out = TempDir::new().expect("baseline out");
    let baseline_path = run_plink_convert(&tmp, &baseline_out, &bed, &bim, &fam, None);

    let swapped_out = TempDir::new().expect("swapped out");
    let swapped_path = run_plink_convert(&tmp, &swapped_out, &bed, &bim, &fam, Some(&fasta));

    let baseline_repo = ParquetGenotypeRepository::new(&baseline_path).expect("open baseline roar");
    let swapped_repo = ParquetGenotypeRepository::new(&swapped_path).expect("open swapped roar");

    assert_eq!(
        baseline_repo.metadata.total_entity_count, swapped_repo.metadata.total_entity_count,
        "reference alignment should not drop swapped variants"
    );
    assert_eq!(baseline_repo.metadata.total_entity_count, 3);

    let report: ConversionReportMetadata = serde_json::from_slice(
        &fs::read(swapped_out.path().join("conversion_report.json")).expect("read report"),
    )
    .expect("parse report");
    assert_eq!(report.report.total_kept, 3);
    assert_eq!(report.report.total_skipped, 0);
    assert_eq!(
        report.report.kept_by_status.get(&AlignmentStatus::Swapped),
        Some(&3)
    );

    let swapped_batch = read_first_parquet_batch(&swapped_path);
    assert_eq!(swapped_batch.num_rows(), 3);

    SwappedConvertFixture {
        baseline_by_pos: load_genotypes_by_position(&baseline_repo),
        swapped_by_pos: load_genotypes_by_position(&swapped_repo),
        swapped_batch,
        minor_allele_encoded: swapped_repo.metadata.minor_allele_encoded,
        sample_set: SampleSet::all_samples(
            baseline_repo.metadata.sample_ids.len() as u32,
            "all".to_string(),
        ),
    }
}

#[test]
fn reference_alignment_writes_columns_report_and_round_trips_bim() {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_reference_fasta(&tmp);
    let (bed, bim, fam) = write_plink_triplet(&tmp);

    let out = TempDir::new().expect("out tmp");
    let output_path = out.path().to_str().unwrap().to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.reference = Some(fasta.to_str().unwrap().to_string());
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("convert");

    let report_path = out.path().join("conversion_report.json");
    assert!(report_path.exists(), "conversion_report.json should exist");
    let report: ConversionReportMetadata =
        serde_json::from_slice(&fs::read(&report_path).expect("read report"))
            .expect("parse report");
    assert_eq!(report.report.total_kept, 3);
    assert_eq!(report.report.total_skipped, 0);
    // Only pos 3 (ref=G, alleles C/A) is unaligned; the palindromic pos 4 now
    // orients against the reference (ref=T=A2 -> Aligned), not Ambiguous.
    assert_eq!(
        report
            .report
            .fallback_by_exception
            .get(&SkipReason::Mismatch),
        Some(&1)
    );
    assert_eq!(
        report
            .report
            .fallback_by_exception
            .get(&SkipReason::Ambiguous),
        None
    );
    assert_eq!(
        report.report.kept_by_status.get(&AlignmentStatus::Aligned),
        Some(&2)
    );
    assert!(read_minor_allele_encoded(out.path()));

    let batch = read_first_parquet_batch(&output_path);
    assert_eq!(batch.num_rows(), 3);
    assert_new_roar_schema_columns(&batch);
    assert!(read_reference_used(out.path()));

    let pos_col = batch
        .column_by_name("pos")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    let ref_col = batch
        .column_by_name("ref")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let alt_col = batch
        .column_by_name("alt")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let encoded_col = batch
        .column_by_name("encoded_allele_is_alt")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();

    assert_eq!(pos_col.value(0), 2);
    assert_eq!(ref_col.value(0), "C");
    assert_eq!(alt_col.value(0), "T");
    assert!(encoded_col.value(0));

    let export_prefix = out.path().join("exported").to_str().unwrap().to_string();
    PlinkExporter::new(PlinkExportConfig {
        input_path: output_path,
        output_prefix: export_prefix.clone(),
        num_threads: 1,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        chromosomes: None,
    })
    .execute()
    .expect("export plink");

    let exported_bim =
        fs::read_to_string(format!("{export_prefix}.bim")).expect("read exported bim");
    assert!(
        exported_bim.contains("\tT\tC"),
        "round-trip BIM should restore A1=T A2=C, got: {exported_bim}"
    );
}

#[test]
fn reference_alignment_drop_mode_skips_unaligned() {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_reference_fasta(&tmp);
    let (bed, bim, fam) = write_plink_triplet(&tmp);

    let out = TempDir::new().expect("out tmp");
    let output_path = out.path().to_str().unwrap().to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.reference = Some(fasta.to_str().unwrap().to_string());
    args.reference_unaligned_variants = ReferenceUnalignedVariants::Drop;
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("convert");

    let report_path = out.path().join("conversion_report.json");
    let report: ConversionReportMetadata =
        serde_json::from_slice(&fs::read(&report_path).expect("read report"))
            .expect("parse report");
    // Drop mode keeps the two reference-oriented variants (pos 2 and the
    // now-oriented palindromic pos 4) and skips only the unaligned pos 3.
    assert_eq!(report.report.total_kept, 2);
    assert_eq!(report.report.total_skipped, 1);
    assert_eq!(
        report.report.skip_counts.get(&SkipReason::Mismatch),
        Some(&1)
    );
    assert_eq!(report.report.skip_counts.get(&SkipReason::Ambiguous), None);

    let batch = read_first_parquet_batch(&output_path);
    assert_eq!(batch.num_rows(), 2);
    // Look the kept rows up by position rather than relying on partition write
    // order: pos 2 (ref=C, Aligned) and pos 4 (palindromic, oriented) survive.
    let by_pos = load_parquet_metadata_by_position(&batch);
    let pos2 = by_pos.get(&2).expect("pos 2 should be kept");
    assert_eq!(pos2.ref_allele, "C");
    assert_eq!(pos2.alt_allele, "T");
    assert!(pos2.encoded_allele_is_alt);
    assert!(by_pos.contains_key(&4), "palindromic pos 4 should be kept");
    assert!(!by_pos.contains_key(&3), "mismatch pos 3 should be dropped");
}

#[test]
fn no_reference_uses_provisional_a1_alt_labels() {
    let tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = write_plink_triplet(&tmp);
    let out = TempDir::new().expect("out");
    let output_path = out.path().to_str().unwrap().to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("convert");

    assert!(
        !out.path().join("conversion_report.json").exists(),
        "report only written when --reference is supplied"
    );

    let batch = read_first_parquet_batch(&output_path);
    assert_eq!(batch.num_rows(), 3);
    assert_new_roar_schema_columns(&batch);
    assert!(!read_reference_used(out.path()));

    let ref_col = batch
        .column_by_name("ref")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let alt_col = batch
        .column_by_name("alt")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let encoded_col = batch
        .column_by_name("encoded_allele_is_alt")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();

    assert_eq!(alt_col.value(0), "T");
    assert_eq!(ref_col.value(0), "C");
    assert!(encoded_col.value(0));
}

#[test]
fn roar_to_roar_preserves_reference_alignment_metadata() {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_reference_fasta(&tmp);
    let (bed, bim, fam) = write_plink_triplet(&tmp);

    let aligned_out = TempDir::new().expect("aligned out");
    let aligned_path = aligned_out.path().to_str().unwrap().to_string();

    let mut plink_args = ConvertArgs::for_plink_bed_triplet(
        aligned_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    plink_args.reference = Some(fasta.to_str().unwrap().to_string());
    plink_args.optimize_layout = false;
    plink_args.working_dir = tmp.path().to_str().unwrap().to_string();
    plink_args.write_mode = WriteMode::Overwrite;

    let mut plink_config = convert_config_from_args(plink_args, &budget(1)).expect("config");
    plink_config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(plink_config).expect("plink convert");

    let roundtrip_out = TempDir::new().expect("roundtrip out");
    let roundtrip_path = roundtrip_out.path().to_str().unwrap().to_string();

    let mut roar_args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    roar_args.bed = None;
    roar_args.bim = None;
    roar_args.fam = None;
    roar_args.from = InputFormat::Roar;
    roar_args.input = Some(aligned_path);
    roar_args.output = roundtrip_path.clone();
    roar_args.optimize_layout = false;
    roar_args.write_mode = WriteMode::Overwrite;
    roar_args.working_dir = tmp.path().to_str().unwrap().to_string();

    let roar_config = convert_config_from_args(roar_args, &budget(1)).expect("roar config");
    execute_roar_conversion(roar_config).expect("roar convert");

    let batch = read_first_parquet_batch(&roundtrip_path);
    assert_eq!(batch.num_rows(), 3);
    assert_new_roar_schema_columns(&batch);
    assert!(read_reference_used(roundtrip_out.path()));
    assert!(read_minor_allele_encoded(roundtrip_out.path()));

    let encoded_col = batch
        .column_by_name("encoded_allele_is_alt")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    let ref_col = batch
        .column_by_name("ref")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let alt_col = batch
        .column_by_name("alt")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();

    assert_eq!(ref_col.value(0), "C");
    assert_eq!(alt_col.value(0), "T");
    assert!(encoded_col.value(0));
}

#[test]
fn swapped_variant_round_trips_through_roar_and_plink_export() {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_reference_fasta(&tmp);
    let (bed, bim, fam) = write_swapped_plink_triplet(&tmp);

    let aligned_out = TempDir::new().expect("aligned out");
    let aligned_path = aligned_out.path().to_str().unwrap().to_string();

    let mut plink_args = ConvertArgs::for_plink_bed_triplet(
        aligned_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    plink_args.reference = Some(fasta.to_str().unwrap().to_string());
    plink_args.optimize_layout = false;
    plink_args.working_dir = tmp.path().to_str().unwrap().to_string();
    plink_args.write_mode = WriteMode::Overwrite;

    let mut plink_config = convert_config_from_args(plink_args, &budget(1)).expect("config");
    plink_config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(plink_config).expect("plink convert");

    let batch = read_first_parquet_batch(&aligned_path);
    assert_eq!(batch.num_rows(), 1);
    assert_new_roar_schema_columns(&batch);
    assert!(read_reference_used(aligned_out.path()));

    let pos_col = batch
        .column_by_name("pos")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    let ref_col = batch
        .column_by_name("ref")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let alt_col = batch
        .column_by_name("alt")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let encoded_col = batch
        .column_by_name("encoded_allele_is_alt")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();

    assert_eq!(pos_col.value(0), 5);
    assert_eq!(ref_col.value(0), "A");
    assert_eq!(alt_col.value(0), "G");
    assert!(
        !encoded_col.value(0),
        "Swapped variants must persist encoded_allele_is_alt=false"
    );

    let roundtrip_out = TempDir::new().expect("roundtrip out");
    let roundtrip_path = roundtrip_out.path().to_str().unwrap().to_string();

    let mut roar_args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    roar_args.bed = None;
    roar_args.bim = None;
    roar_args.fam = None;
    roar_args.from = InputFormat::Roar;
    roar_args.input = Some(aligned_path.clone());
    roar_args.output = roundtrip_path.clone();
    roar_args.optimize_layout = false;
    roar_args.write_mode = WriteMode::Overwrite;
    roar_args.working_dir = tmp.path().to_str().unwrap().to_string();

    let roar_config = convert_config_from_args(roar_args, &budget(1)).expect("roar config");
    execute_roar_conversion(roar_config).expect("roar convert");

    let roundtrip_batch = read_first_parquet_batch(&roundtrip_path);
    assert_new_roar_schema_columns(&roundtrip_batch);
    assert!(read_reference_used(roundtrip_out.path()));
    let encoded_col = roundtrip_batch
        .column_by_name("encoded_allele_is_alt")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    assert!(
        !encoded_col.value(0),
        "roar→roar must preserve encoded_allele_is_alt=false for Swapped variants"
    );

    let export_prefix = roundtrip_out
        .path()
        .join("exported_swapped")
        .to_str()
        .unwrap()
        .to_string();
    PlinkExporter::new(PlinkExportConfig {
        input_path: roundtrip_path,
        output_prefix: export_prefix.clone(),
        num_threads: 1,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        chromosomes: None,
    })
    .execute()
    .expect("export plink");

    let exported_bim =
        fs::read_to_string(format!("{export_prefix}.bim")).expect("read exported bim");
    assert!(
        exported_bim.contains("\tG\tA"),
        "Tier A swapped export should write stored alt/ref as PLINK A1/A2 (G/A), got: {exported_bim}"
    );
}

#[test]
fn indel_reference_alignment_keeps_and_exports_original_alleles() {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_indel_reference_fasta(&tmp);
    let (bed, bim, fam) = write_indel_plink_triplet(&tmp);

    let out = TempDir::new().expect("out");
    let output_path = out.path().to_str().unwrap().to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.reference = Some(fasta.to_str().unwrap().to_string());
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("plink convert");

    let batch = read_first_parquet_batch(&output_path);
    assert_eq!(batch.num_rows(), 1);
    assert_new_roar_schema_columns(&batch);
    assert!(read_reference_used(out.path()));

    let pos_col = batch
        .column_by_name("pos")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    let ref_col = batch
        .column_by_name("ref")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let alt_col = batch
        .column_by_name("alt")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let encoded_col = batch
        .column_by_name("encoded_allele_is_alt")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();

    assert_eq!(pos_col.value(0), 10);
    assert_eq!(ref_col.value(0), "G");
    assert_eq!(alt_col.value(0), "GA");
    assert!(encoded_col.value(0));

    let export_prefix = out
        .path()
        .join("exported_indel")
        .to_str()
        .unwrap()
        .to_string();
    PlinkExporter::new(PlinkExportConfig {
        input_path: output_path,
        output_prefix: export_prefix.clone(),
        num_threads: 1,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        chromosomes: None,
    })
    .execute()
    .expect("export plink");

    let exported_bim =
        fs::read_to_string(format!("{export_prefix}.bim")).expect("read exported bim");
    assert!(
        exported_bim.contains("\tGA\tG"),
        "indel round-trip BIM should restore A1=GA A2=G, got: {exported_bim}"
    );
}

fn collect_parquet_ids(batch: &arrow::record_batch::RecordBatch) -> Vec<String> {
    let id_col =
        empiroar_genotype_io::parquet_utils::genotype_source::genetic_entity_id_array(batch)
            .unwrap();
    (0..batch.num_rows())
        .map(|row| id_col.value(row).to_string())
        .collect()
}

/// Regression: two co-located insertions must survive
/// conversion with distinct `genetic_entity_id`s. The reported symptom was
/// duplicate ids in the *output dataset* (not merely an aligner return value),
/// so this asserts on the written parquet. `C -> CT` and `C -> CTT` orient
/// against a reference where only the single-base `C` matches, so both are
/// `Aligned` (REF=C) and keep distinct ALT-bearing ids.
#[test]
fn colocated_insertions_keep_distinct_ids_in_parquet() {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_colocated_insertion_reference_fasta(&tmp);
    let (bed, bim, fam) = write_colocated_insertion_plink_triplet(&tmp);

    let out = TempDir::new().expect("out");
    let output_path = run_plink_convert(&tmp, &out, &bed, &bim, &fam, Some(&fasta));

    let report: ConversionReportMetadata = serde_json::from_slice(
        &fs::read(out.path().join("conversion_report.json")).expect("read report"),
    )
    .expect("parse report");
    assert_eq!(report.report.total_kept, 2, "both insertions kept");
    assert_eq!(report.report.total_skipped, 0);
    assert_eq!(
        report.report.kept_by_status.get(&AlignmentStatus::Aligned),
        Some(&2),
        "both co-located insertions orient as Aligned (REF=C)"
    );

    let batch = read_first_parquet_batch(&output_path);
    assert_eq!(batch.num_rows(), 2);

    let ids = collect_parquet_ids(&batch);
    let unique: std::collections::HashSet<&String> = ids.iter().collect();
    assert_eq!(
        unique.len(),
        ids.len(),
        "co-located insertions must not collapse to a duplicate id, got {ids:?}"
    );
    assert!(
        ids.iter().any(|id| id == "chr1:1:C:CT"),
        "expected C->CT id, got {ids:?}"
    );
    assert!(
        ids.iter().any(|id| id == "chr1:1:C:CTT"),
        "expected C->CTT id, got {ids:?}"
    );

    let by_row: Vec<(String, String)> = {
        let ref_col = batch
            .column_by_name("ref")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let alt_col = batch
            .column_by_name("alt")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        (0..batch.num_rows())
            .map(|row| {
                (
                    ref_col.value(row).to_string(),
                    alt_col.value(row).to_string(),
                )
            })
            .collect()
    };
    for (ref_allele, _) in &by_row {
        assert_eq!(ref_allele, "C", "single-base C must be REF for both rows");
    }
}

#[test]
fn conversion_report_truncates_skipped_variant_list_at_scale() {
    let skip_count = SKIPPED_VARIANTS_SAMPLE_LIMIT + 5;
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_all_a_reference_fasta(&tmp, skip_count + 10);
    let (bed, bim, fam) = write_high_skip_plink_triplet(&tmp, skip_count);

    let out = TempDir::new().expect("out");
    let output_path = out.path().to_str().unwrap().to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.reference = Some(fasta.to_str().unwrap().to_string());
    args.reference_unaligned_variants = ReferenceUnalignedVariants::Drop;
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("plink convert");

    let report_path = out.path().join("conversion_report.json");
    let report: ConversionReportMetadata =
        serde_json::from_slice(&fs::read(&report_path).expect("read report"))
            .expect("parse report");

    assert_eq!(report.report.total_input, skip_count);
    assert_eq!(report.report.total_kept, 0);
    assert_eq!(report.report.total_skipped, skip_count);
    assert_eq!(
        report.report.skip_counts.get(&SkipReason::Mismatch),
        Some(&skip_count)
    );
    assert_eq!(
        report.report.skipped_variants.len(),
        SKIPPED_VARIANTS_SAMPLE_LIMIT
    );
    assert!(report.report.skipped_variants_truncated);

    let repo = ParquetGenotypeRepository::new(&output_path).expect("open roar");
    assert_eq!(repo.metadata.total_entity_count, 0);
}

#[test]
fn reference_aligned_convert_preserves_genotypes_and_qc_metrics() {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_reference_fasta(&tmp);
    let (bed, bim, fam) = write_reference_aligned_plink_triplet(&tmp);

    let baseline_out = TempDir::new().expect("baseline out");
    let baseline_path = run_plink_convert(&tmp, &baseline_out, &bed, &bim, &fam, None);

    let aligned_out = TempDir::new().expect("aligned out");
    let aligned_path = run_plink_convert(&tmp, &aligned_out, &bed, &bim, &fam, Some(&fasta));

    let baseline_repo = ParquetGenotypeRepository::new(&baseline_path).expect("open baseline roar");
    let aligned_repo = ParquetGenotypeRepository::new(&aligned_path).expect("open aligned roar");

    assert_eq!(
        baseline_repo.metadata.total_entity_count, aligned_repo.metadata.total_entity_count,
        "reference alignment should not drop reference-aligned variants"
    );
    assert_eq!(baseline_repo.metadata.total_entity_count, 3);

    let report: ConversionReportMetadata = serde_json::from_slice(
        &fs::read(aligned_out.path().join("conversion_report.json")).expect("read report"),
    )
    .expect("parse report");
    assert_eq!(report.report.total_kept, 3);
    assert_eq!(report.report.total_skipped, 0);
    assert_eq!(
        report.report.kept_by_status.get(&AlignmentStatus::Aligned),
        Some(&3)
    );

    let baseline_by_pos = load_genotypes_by_position(&baseline_repo);
    let aligned_by_pos = load_genotypes_by_position(&aligned_repo);
    assert_eq!(baseline_by_pos.len(), 3);
    assert_eq!(aligned_by_pos.len(), 3);

    let sample_set = SampleSet::all_samples(
        baseline_repo.metadata.sample_ids.len() as u32,
        "all".to_string(),
    );
    let master_n = sample_set.samples.maximum().map(|i| i + 1).unwrap_or(0);
    assert_genotypes_and_qc_match_by_position(
        &baseline_by_pos,
        &aligned_by_pos,
        &sample_set,
        true,
        master_n,
    );
}

#[test]
fn reference_swapped_convert_preserves_genotypes_and_qc_metrics() {
    let fixture = run_swapped_reference_convert_fixture();
    assert_swapped_canonical_parquet_metadata(&fixture.swapped_batch);
    assert_biological_qc_match_by_position(
        &fixture.baseline_by_pos,
        &fixture.swapped_by_pos,
        &fixture.sample_set,
        fixture.minor_allele_encoded,
    );
}

#[test]
fn reference_swapped_minor_encoded_no_flip_storage_is_alt_coded() {
    let fixture = run_swapped_reference_convert_fixture();
    let metadata_by_pos = load_parquet_metadata_by_position(&fixture.swapped_batch);
    assert!(
        fixture.minor_allele_encoded,
        "the swapped fixture must be Tier A minor-encoded"
    );

    let master_n = fixture
        .sample_set
        .samples
        .maximum()
        .map(|i| i + 1)
        .unwrap_or(0);

    let pos2 = fixture.swapped_by_pos.get(&2).expect("pos 2 genotype");
    let md2 = metadata_by_pos
        .get(&2)
        .expect("missing parquet metadata for pos 2");
    assert!(!md2.encoded_allele_is_alt, "pos 2 fixture must be Swapped");
    assert!(
        !pos2.encoded_allele_flip(),
        "pos 2 fixture must store ALT homozygotes"
    );

    let canonical_pos2 = calculate_decoded_variant_qc_metrics(
        pos2,
        &fixture.sample_set,
        md2.encoded_allele_is_alt,
        true,
        true,
        master_n,
    );
    use empiroar_core::genotype_orientation::naive_bitmap_counts;

    for (pos, genotype) in &fixture.swapped_by_pos {
        let md = metadata_by_pos
            .get(pos)
            .unwrap_or_else(|| panic!("missing parquet metadata for pos {pos}"));
        assert!(!md.encoded_allele_is_alt, "pos {pos} must be Swapped");
        assert!(
            !genotype.encoded_allele_flip(),
            "pos {pos} must store ALT homozygotes"
        );
        let canonical = calculate_decoded_variant_qc_metrics(
            genotype,
            &fixture.sample_set,
            md.encoded_allele_is_alt,
            true,
            true,
            master_n,
        );
        let (_, storage_slot_homs, _, _) =
            naive_bitmap_counts(genotype, &fixture.sample_set.samples);
        assert_eq!(
            storage_slot_homs, canonical.n_hom_alt as u64,
            "pos {pos} no-flip storage must already contain ALT homozygotes"
        );
    }

    assert_eq!(canonical_pos2.n_hom_ref, 7, "pos 2 oriented hom REF count");
    assert_eq!(canonical_pos2.n_hom_alt, 1, "pos 2 oriented hom ALT count");
    assert_eq!(canonical_pos2.n_het, 3, "pos 2 het count");
    assert_eq!(canonical_pos2.ac, 5, "pos 2 ALT allele count (T)");
    assert_eq!(canonical_pos2.mac, 5, "pos 2 MAC for ALT=T");
}

/// Regression guard for silent dosage inversion when A1 is declared the
/// reference allele.
///
/// `--bim-ref-allele a1` labels A1 as REF, so `encoded_allele_is_alt` must be
/// false. If it were hardcoded true (the historical bug), orientation-aware QC
/// would read dosage against the wrong allele and biological het/hom-alt/MAC
/// would diverge from the no-reference baseline. Trusting the declaration with
/// no FASTA exercises the `Swapped` (A1=REF) path directly.
#[test]
fn bim_ref_allele_a1_labels_a1_ref_and_preserves_genotypes() {
    let tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = write_mismatch_plink_triplet(&tmp);

    // Baseline: no reference, no declaration -> provisional A1=ALT,
    // encoded_allele_is_alt=true.
    let baseline_out = TempDir::new().expect("baseline out");
    let baseline_path = run_plink_convert(&tmp, &baseline_out, &bed, &bim, &fam, None);

    // Declare A1 as REF (trusted, no FASTA) -> A1=REF, encoded_allele_is_alt=false.
    let declared_out = TempDir::new().expect("declared out");
    let declared_path = run_plink_convert_with_bim_ref_allele(
        &tmp,
        &declared_out,
        &bed,
        &bim,
        &fam,
        None,
        BimRefAllele::A1,
    );

    // Parquet must carry REF=G (A1), ALT=T (A2), encoded_allele_is_alt=false.
    let declared_batch = read_first_parquet_batch(&declared_path);
    let md_by_pos = load_parquet_metadata_by_position(&declared_batch);
    let md = md_by_pos.get(&5).expect("missing pos 5 declared row");
    assert_eq!(md.ref_allele, "G", "--bim-ref-allele a1 labels A1 as REF");
    assert_eq!(md.alt_allele, "T", "--bim-ref-allele a1 labels A2 as ALT");
    assert!(
        !md.encoded_allele_is_alt,
        "counted allele A1 is REF, so encoded_allele_is_alt must be false"
    );

    // Biological calls must survive the label swap: reading dosage against the
    // (false) orientation flag must reproduce the no-reference baseline.
    let baseline_repo = ParquetGenotypeRepository::new(&baseline_path).expect("open baseline roar");
    let declared_repo = ParquetGenotypeRepository::new(&declared_path).expect("open declared roar");
    let baseline_by_pos = load_genotypes_by_position(&baseline_repo);
    let declared_by_pos = load_genotypes_by_position(&declared_repo);
    let sample_set = SampleSet::all_samples(
        baseline_repo.metadata.sample_ids.len() as u32,
        "all".to_string(),
    );
    assert_biological_qc_match_by_position(
        &baseline_by_pos,
        &declared_by_pos,
        &sample_set,
        declared_repo.metadata.minor_allele_encoded,
    );
}

#[test]
fn embed_variant_qc_flag_rejects_plink_convert() {
    let tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = write_plink_triplet(&tmp);
    let out = TempDir::new().expect("out");

    let mut args = ConvertArgs::for_plink_bed_triplet(
        out.path().to_str().unwrap().to_string(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.embed_variant_qc = true;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let config = convert_config_from_args(args, &budget(1)).expect("config");
    let err = execute_plink_conversion(config).expect_err("embed flag must fail fast");
    assert!(
        err.to_string().contains("not yet implemented"),
        "unexpected error: {err}"
    );
}

/// BIM whose column-2 id is an rsID, not a `chrom:pos:ref:alt` identifier.
/// Under `--ref-from-id` the id cannot orient REF/ALT; the source would
/// synthesize one from A1/A2, so the preflight must reject it.
fn write_rsid_plink_triplet(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let bed = dir.path().join("rsid.bed");
    let bim = dir.path().join("rsid.bim");
    let fam = dir.path().join("rsid.fam");

    let mut bim_file = File::create(&bim).unwrap();
    writeln!(bim_file, "1\trs12345\t0\t2\tT\tC").unwrap();

    let mut fam_file = File::create(&fam).unwrap();
    writeln!(fam_file, "0\tS1\t0\t0\t0\t-9").unwrap();

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(&[0b00u8]).unwrap();
    (bed, bim, fam)
}

/// BIM carrying a genuine `chrom:pos:ref:alt` id at pos 2 (ref=C from the
/// shared `write_reference_fasta`). The id declares REF=C, ALT=T; A1=T, A2=C.
fn write_cpra_plink_triplet(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let bed = dir.path().join("cpra.bed");
    let bim = dir.path().join("cpra.bim");
    let fam = dir.path().join("cpra.fam");

    let mut bim_file = File::create(&bim).unwrap();
    writeln!(bim_file, "1\t1:2:C:T\t0\t2\tT\tC").unwrap();

    let mut fam_file = File::create(&fam).unwrap();
    writeln!(fam_file, "0\tS1\t0\t0\t0\t-9").unwrap();

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(&[0b00u8]).unwrap();
    (bed, bim, fam)
}

/// `--ref-from-id` on an rsID BIM must fail fast: the id cannot orient REF/ALT
/// and the source would otherwise synthesize a CPRA id from the A1/A2 columns,
/// silently orienting by minor/major column order. The run must error naming
/// the BIM file and the offending id, and must not commit output.
#[test]
fn ref_from_id_rejects_rsid_bim_before_writing() {
    let tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = write_rsid_plink_triplet(&tmp);

    let out = TempDir::new().expect("out");
    let output_path = out.path().to_str().unwrap().to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.ref_from_id = true;
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    let err = execute_plink_conversion(config).expect_err("rsID BIM must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("rs12345"),
        "error must name the offending id: {msg}"
    );
    assert!(
        msg.contains("--ref-from-id"),
        "error must cite the offending flag: {msg}"
    );
    assert!(
        !out.path().join("metadata.json").exists(),
        "rejected conversion must not commit dataset metadata"
    );
}

/// `--ref-from-id` on a genuine CPRA BIM still converts and orients: the id
/// declares REF=C, ALT=T at pos 2 (ref=C), validated against the FASTA, so the
/// guard is not over-broad.
#[test]
fn ref_from_id_accepts_genuine_cpra_bim() {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_reference_fasta(&tmp);
    let (bed, bim, fam) = write_cpra_plink_triplet(&tmp);

    let out = TempDir::new().expect("out");
    let output_path = out.path().to_str().unwrap().to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.ref_from_id = true;
    args.reference = Some(fasta.to_str().unwrap().to_string());
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("genuine CPRA BIM must convert");

    let batch = read_first_parquet_batch(&output_path);
    assert_eq!(batch.num_rows(), 1);
    let ref_col = batch
        .column_by_name("ref")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let alt_col = batch
        .column_by_name("alt")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(ref_col.value(0), "C", "id-declared REF=C must be honored");
    assert_eq!(alt_col.value(0), "T", "id-declared ALT=T must be honored");
}

/// Single-row BIM at pos 2 (ref=C from `write_reference_fasta`) with A1=T,
/// A2=C. Declaring `--bim-ref-allele a1` asserts REF=T, which conflicts with
/// the FASTA. Reuses the CPRA fixture's shape but with a plain id so the row is
/// oriented purely by the declaration.
fn write_declared_conflict_plink_triplet(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let bed = dir.path().join("declared_conflict.bed");
    let bim = dir.path().join("declared_conflict.bim");
    let fam = dir.path().join("declared_conflict.fam");

    let mut bim_file = File::create(&bim).unwrap();
    writeln!(bim_file, "1\tv1\t0\t2\tT\tC").unwrap();

    let mut fam_file = File::create(&fam).unwrap();
    writeln!(fam_file, "0\tS1\t0\t0\t0\t-9").unwrap();

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(&[0b00u8]).unwrap();
    (bed, bim, fam)
}

/// End-to-end: `--bim-ref-allele a1` declares A1=T as REF, but the FASTA base is
/// C. Under the default `Keep` policy the explicit declaration is authoritative,
/// so the row is written with REF=T, ALT=C -- not the provisional REF=C, ALT=T
/// that an unknown-orientation fallback would produce.
/// The reference disagreement is still surfaced via `fallback_by_exception`.
#[test]
fn declared_bim_ref_allele_conflict_honored_under_keep() {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_reference_fasta(&tmp);
    let (bed, bim, fam) = write_declared_conflict_plink_triplet(&tmp);

    let out = TempDir::new().expect("out");
    let output_path = out.path().to_str().unwrap().to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.reference = Some(fasta.to_str().unwrap().to_string());
    args.bim_ref_allele = BimRefAllele::A1;
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("declared-conflict convert");

    let batch = read_first_parquet_batch(&output_path);
    assert_eq!(batch.num_rows(), 1, "the row must be kept, not skipped");
    let ref_col = batch
        .column_by_name("ref")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let alt_col = batch
        .column_by_name("alt")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(
        ref_col.value(0),
        "T",
        "declared A1=T must be honored as REF, not the provisional A2=C"
    );
    assert_eq!(alt_col.value(0), "C");

    let report_path = out.path().join("conversion_report.json");
    let report: ConversionReportMetadata =
        serde_json::from_slice(&fs::read(&report_path).expect("read report"))
            .expect("parse report");
    assert_eq!(report.report.total_kept, 1);
    assert_eq!(report.report.total_skipped, 0);
    assert_eq!(
        report
            .report
            .fallback_by_exception
            .get(&SkipReason::ExplicitReferenceConflict),
        Some(&1),
        "FASTA disagreement on an explicit override must use its own report bucket"
    );
    assert_eq!(
        report
            .report
            .fallback_by_exception
            .get(&SkipReason::Mismatch),
        None,
        "unknown-path Mismatch must not absorb honored explicit conflicts"
    );
}

/// Roar re-convert must preserve honored explicit-override alleles and their
/// `info.reference_alignment` annotation; the roar ingest path does not
/// re-evaluate orientation against a supplied FASTA.
#[test]
fn roar_to_roar_preserves_honored_explicit_reference_conflict() {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_reference_fasta(&tmp);
    let (bed, bim, fam) = write_declared_conflict_plink_triplet(&tmp);

    let aligned_out = TempDir::new().expect("aligned out");
    let aligned_path = aligned_out.path().to_str().unwrap().to_string();

    let mut plink_args = ConvertArgs::for_plink_bed_triplet(
        aligned_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    plink_args.reference = Some(fasta.to_str().unwrap().to_string());
    plink_args.bim_ref_allele = BimRefAllele::A1;
    plink_args.optimize_layout = false;
    plink_args.working_dir = tmp.path().to_str().unwrap().to_string();
    plink_args.write_mode = WriteMode::Overwrite;

    let mut plink_config = convert_config_from_args(plink_args, &budget(1)).expect("config");
    plink_config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(plink_config).expect("declared-conflict convert");

    let first_pass = read_first_parquet_batch(&aligned_path);
    assert_eq!(first_pass.num_rows(), 1);
    let first_info = parquet_utils::variant_info::read_info_from_batch(&first_pass, 0);
    assert_eq!(
        first_info.reference_alignment.as_deref(),
        Some("ExplicitReferenceConflict")
    );

    let roundtrip_out = TempDir::new().expect("roundtrip out");
    let roundtrip_path = roundtrip_out.path().to_str().unwrap().to_string();

    let mut roar_args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    roar_args.bed = None;
    roar_args.bim = None;
    roar_args.fam = None;
    roar_args.from = InputFormat::Roar;
    roar_args.input = Some(aligned_path);
    roar_args.output = roundtrip_path.clone();
    roar_args.reference = Some(fasta.to_str().unwrap().to_string());
    roar_args.optimize_layout = false;
    roar_args.write_mode = WriteMode::Overwrite;
    roar_args.working_dir = tmp.path().to_str().unwrap().to_string();

    let roar_config = convert_config_from_args(roar_args, &budget(1)).expect("roar config");
    execute_roar_conversion(roar_config).expect("roar convert");

    let batch = read_first_parquet_batch(&roundtrip_path);
    assert_eq!(batch.num_rows(), 1);
    assert_new_roar_schema_columns(&batch);

    let ref_col = batch
        .column_by_name("ref")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let alt_col = batch
        .column_by_name("alt")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let encoded_col = batch
        .column_by_name("encoded_allele_is_alt")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();

    assert_eq!(
        ref_col.value(0),
        "T",
        "re-convert must not flip honored REF=T to FASTA C"
    );
    assert_eq!(alt_col.value(0), "C");
    assert!(
        !encoded_col.value(0),
        "A1=T honored as REF must stay Swapped after re-convert"
    );

    let roundtrip_info = parquet_utils::variant_info::read_info_from_batch(&batch, 0);
    assert_eq!(
        roundtrip_info.reference_alignment, None,
        "roar re-convert does not re-run alignment and currently clears \
         info.reference_alignment; alleles above are the contract that must not flip"
    );
}
