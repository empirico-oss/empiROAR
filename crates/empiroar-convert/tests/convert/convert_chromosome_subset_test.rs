//! End-to-end coverage for the concurrent-convert wiring: the `--chromosomes` subset
//! and the CAS metadata commit on the PLINK conversion path.
//!
//! Drives the real `execute_plink_conversion` (not just the writer) so the
//! whole pipeline is exercised: chromosome enumeration, the subset filter, and
//! `commit_metadata_incremental_cas` producing `metadata.json`.

use std::fs;
use std::path::Path;

use empiroar_convert::run::ConvertConfig;
use empiroar_convert::{execute_plink_conversion, ConvertInputFormat};
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
use empiroar_genotype_io::parquet_utils::ParquetDatasetMetadata;
use empiroar_storage::WriteMode;
use tempfile::TempDir;

const PLINK_BED_MAGIC: [u8; 3] = [0x6C, 0x1B, 0x01];

/// Encode one variant row: 2 bits/sample LSB-first (0=hom A1, 1=missing,
/// 2=het, 3=hom A2). Length must equal the sample count.
fn encode_variant(samples: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len().div_ceil(4));
    for chunk in samples.chunks(4) {
        let mut b = 0u8;
        for (idx, g) in chunk.iter().enumerate() {
            b |= (g & 0b11) << (2 * idx);
        }
        out.push(b);
    }
    out
}

/// Write a BED/BIM/FAM triplet spanning two chromosomes (chr1, chr2) with a
/// fixed sample count so tests only need to check chromosome routing/subset.
fn write_two_chrom_triplet(dir: &Path, stem: &str) {
    const NUM_SAMPLES: usize = 8;
    // (bim_col1, id_chrom, pos) rows: two chr1 variants, two chr2 variants.
    let rows: [(&str, &str, u32); 4] = [
        ("1", "chr1", 1_000_000),
        ("1", "chr1", 1_000_100),
        ("2", "chr2", 2_000_000),
        ("2", "chr2", 2_000_100),
    ];

    let fam = (0..NUM_SAMPLES)
        .map(|i| format!("S{:04} S{:04} 0 0 0 -9", i + 1, i + 1))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    fs::write(dir.join(format!("{stem}.fam")), fam).expect("write fam");

    let bim = rows
        .iter()
        .map(|(col1, chrom, pos)| format!("{col1}\t{chrom}:{pos}:A:G\t0\t{pos}\tA\tG"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    fs::write(dir.join(format!("{stem}.bim")), bim).expect("write bim");

    let mut bed = PLINK_BED_MAGIC.to_vec();
    for _ in &rows {
        bed.extend(encode_variant(&[0, 3, 2, 0, 3, 3, 2, 0]));
    }
    fs::write(dir.join(format!("{stem}.bed")), bed).expect("write bed");
}

/// Build a `ConvertConfig` for a PLINK bed/bim/fam ingest into `output`,
/// requesting the given chromosome subset (`None` = all) and write mode.
fn plink_config(
    dir: &Path,
    stem: &str,
    output: &Path,
    chromosomes: Option<Vec<String>>,
    write_mode: WriteMode,
) -> ConvertConfig {
    ConvertConfig {
        input_path: None,
        concat_samples: Vec::new(),
        concat_outer: false,
        bed_path: Some(
            dir.join(format!("{stem}.bed"))
                .to_string_lossy()
                .into_owned(),
        ),
        bim_path: Some(
            dir.join(format!("{stem}.bim"))
                .to_string_lossy()
                .into_owned(),
        ),
        fam_path: Some(
            dir.join(format!("{stem}.fam"))
                .to_string_lossy()
                .into_owned(),
        ),
        bed_glob: None,
        from: ConvertInputFormat::Plink,
        to: empiroar_convert::ConvertOutputFormat::Roar,
        exclude_sample_set_file: None,
        output_path: output.to_string_lossy().into_owned(),
        chromosomes,
        num_threads: 1,
        rows_per_batch: 10,
        batches_per_file: 1,
        genotype_compression: GenotypeColumnCompression::default(),
        description: "subset test".to_string(),
        write_mode,
        backup_metadata: false,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        working_dir: dir.join("work").to_string_lossy().into_owned(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        layout_optimization: empiroar_convert::optimize_layout::LayoutOptimization::Disabled,
        reference_path: None,
        reference_unaligned_variants: empiroar_core::ReferenceUnalignedVariants::Keep,
        bim_ref_allele: empiroar_core::BimRefAllele::Unknown,
        ref_from_id: false,
        embed_variant_qc: false,
        embed_variant_qc_hwe: false,
        hard_calls: None,
        vcf: Default::default(),
        bgen: Default::default(),
        bgen_export: Default::default(),
        pgen: Default::default(),
        trees: Default::default(),
    }
}

fn read_metadata(output: &Path) -> ParquetDatasetMetadata {
    let bytes = fs::read(output.join("metadata.json")).expect("read metadata.json");
    serde_json::from_slice(&bytes).expect("parse metadata.json")
}

#[test]
fn chromosome_subset_processes_only_requested_chromosome() {
    let tmp = TempDir::new().expect("temp dir");
    write_two_chrom_triplet(tmp.path(), "probe");
    let output = tmp.path().join("out");

    // Own only chr1: chr2 must be entirely skipped (no dir, no mappings).
    let config = plink_config(
        tmp.path(),
        "probe",
        &output,
        Some(vec!["chr1".to_string()]),
        WriteMode::ErrorIfExists,
    );
    execute_plink_conversion(config).expect("convert chr1 subset");

    assert!(
        output.join("chrom=chr1").exists(),
        "chr1 partition dir must be written"
    );
    assert!(
        !output.join("chrom=chr2").exists(),
        "chr2 must not be written when it is outside the requested subset"
    );

    let metadata = read_metadata(&output);
    assert!(
        metadata.file_mappings.iter().all(|m| m.chrom == "chr1"),
        "metadata must only contain chr1 mappings, got {:?}",
        metadata
            .file_mappings
            .iter()
            .map(|m| &m.chrom)
            .collect::<Vec<_>>()
    );
    assert!(
        !metadata.file_mappings.is_empty(),
        "chr1 must produce at least one mapping"
    );
    // CAS commit derives total_entity_count from the summed per-file row_count.
    let expected: usize = metadata.file_mappings.iter().map(|m| m.row_count).sum();
    assert_eq!(
        metadata.total_entity_count, expected,
        "total_entity_count must equal the sum of per-file row_count (CAS-derived)"
    );
    assert_eq!(
        metadata.total_entity_count, 2,
        "chr1 has two variants in the fixture"
    );
}

#[test]
fn disjoint_subsets_append_into_one_dataset_via_cas_commit() {
    let tmp = TempDir::new().expect("temp dir");
    write_two_chrom_triplet(tmp.path(), "probe");
    let output = tmp.path().join("out");

    // First writer owns chr1 (fresh dataset), second appends chr2. Both go
    // through commit_metadata_incremental_cas; the second must merge onto the
    // first's metadata rather than clobber it.
    let chr1 = plink_config(
        tmp.path(),
        "probe",
        &output,
        Some(vec!["chr1".to_string()]),
        WriteMode::ErrorIfExists,
    );
    execute_plink_conversion(chr1).expect("convert chr1");

    let chr2 = plink_config(
        tmp.path(),
        "probe",
        &output,
        Some(vec!["chr2".to_string()]),
        WriteMode::AppendSkipExisting,
    );
    execute_plink_conversion(chr2).expect("convert chr2 (append)");

    let metadata = read_metadata(&output);
    let mut chroms: Vec<String> = metadata
        .file_mappings
        .iter()
        .map(|m| m.chrom.clone())
        .collect();
    chroms.sort();
    chroms.dedup();
    assert_eq!(
        chroms,
        vec!["chr1".to_string(), "chr2".to_string()],
        "CAS commit must union both writers' chromosomes into one metadata.json"
    );
    assert_eq!(
        metadata.total_entity_count, 4,
        "union of chr1 (2) + chr2 (2) variants; count is the sum of deduped row_counts"
    );
}
