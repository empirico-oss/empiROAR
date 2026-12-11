//! Integration coverage for the BIM-col-1 / SNP-ID disagreement that would
//! silently drop chr23 / chrX variants during convert.
//!
//! Exercises the same plumbing used by the CLI's `execute_triplet_conversion`:
//! `PlinkGenotypeSource` + `write_chrom_partitions_with_mappings`.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use arrow::array::StringArray;
use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::{
    make_genotypes_schema, write_chrom_partitions_with_mappings, ParquetSerializingSource,
    PlinkGenotypeSource, VariantSource,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use tempfile::TempDir;

const PLINK_BED_MAGIC: [u8; 3] = [0x6C, 0x1B, 0x01];

/// One synthetic variant row: 2 bits per sample LSB-first, values {0=hom A1,
/// 1=missing, 2=het, 3=hom A2}. Length must equal the caller's sample count.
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

/// Write a BED/BIM/FAM triplet; every variant shares the same 8-sample
/// genotype pattern so tests only need to verify chromosome routing.
fn write_triplet(
    dir: &Path,
    stem: &str,
    bim_col1: &str,
    variant_id_chrom: &str,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    const NUM_SAMPLES: usize = 8;
    let positions = [
        1_000_000u32,
        1_000_100,
        1_000_200,
        1_000_300,
        1_000_400,
        1_000_500,
    ];
    let patterns: [[u8; NUM_SAMPLES]; 6] = [
        [0, 3, 2, 0, 3, 3, 2, 0],
        [3, 3, 0, 2, 3, 0, 2, 3],
        [2, 0, 3, 3, 2, 2, 0, 3],
        [0, 2, 2, 3, 0, 3, 3, 2],
        [3, 2, 0, 3, 2, 0, 3, 2],
        [2, 3, 3, 0, 0, 2, 2, 3],
    ];

    let fam = (0..NUM_SAMPLES)
        .map(|i| format!("S{:04} S{:04} 0 0 0 -9", i + 1, i + 1))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let fam_path = dir.join(format!("{stem}.fam"));
    fs::write(&fam_path, fam).expect("write fam");

    let bim = positions
        .iter()
        .map(|&pos| format!("{bim_col1}\t{variant_id_chrom}:{pos}:A:G\t0\t{pos}\tA\tG"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let bim_path = dir.join(format!("{stem}.bim"));
    fs::write(&bim_path, bim).expect("write bim");

    let mut bed = PLINK_BED_MAGIC.to_vec();
    for pat in &patterns {
        bed.extend(encode_variant(pat));
    }
    let bed_path = dir.join(format!("{stem}.bed"));
    fs::write(&bed_path, bed).expect("write bed");

    (bed_path, bim_path, fam_path)
}

struct ConvertedColumns {
    chroms: Vec<String>,
    ids: Vec<String>,
    refs: Vec<String>,
    alts: Vec<String>,
    positions: Vec<u32>,
}

fn run_convert_and_read(
    bim_col1: &str,
    snp_id_chrom: &str,
) -> (ConvertedColumns, std::path::PathBuf) {
    let tmp = TempDir::new().expect("temp dir");
    let (bed, bim, fam) = write_triplet(tmp.path(), "probe", bim_col1, snp_id_chrom);
    let output_dir = tmp.path().join("out");
    fs::create_dir_all(&output_dir).expect("mkdir out");

    let source = ParquetSerializingSource::new(
        PlinkGenotypeSource::new(&bed, &bim, &fam).expect("plink source"),
    );
    let chroms = source.get_chromosomes();
    assert_eq!(
        chroms,
        vec!["chrX".to_string()],
        "canonical chromosome routing should produce chrX"
    );
    assert_eq!(source.get_variants_per_chrom("chrX"), 6);

    let schema = make_genotypes_schema();
    let write_options = GenotypeShardWriteOptions {
        rows_per_batch: 10,
        batches_per_file: 1,
        ..Default::default()
    };
    let summary = write_chrom_partitions_with_mappings(
        output_dir.to_str().expect("utf8 path"),
        "chrX",
        0,
        Arc::clone(&schema),
        &source,
        &write_options,
    )
    .expect("write chrom partitions");
    assert_eq!(summary.rows_written, 6);
    assert_eq!(summary.files_written, 1);

    let part_path = output_dir.join("chrom=chrX").join("part-0.parquet");
    assert!(
        part_path.exists(),
        "expected chrom=chrX/part-0.parquet to exist"
    );

    let file = fs::File::open(&part_path).expect("open parquet");
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("parquet reader builder")
        .build()
        .expect("parquet reader");

    let mut cols = ConvertedColumns {
        chroms: Vec::new(),
        ids: Vec::new(),
        refs: Vec::new(),
        alts: Vec::new(),
        positions: Vec::new(),
    };
    for batch in reader {
        let batch = batch.expect("batch");
        let chrom_arr = batch
            .column_by_name("chrom")
            .expect("chrom column")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("chrom string array");
        let id_arr =
            empiroar_genotype_io::parquet_utils::genotype_source::genetic_entity_id_array(&batch)
                .expect("genetic_entity_id column");
        let ref_arr = batch
            .column_by_name("ref")
            .expect("ref column")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("ref string array");
        let alt_arr = batch
            .column_by_name("alt")
            .expect("alt column")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("alt string array");
        let pos_arr = batch
            .column_by_name("pos")
            .expect("pos column")
            .as_any()
            .downcast_ref::<arrow::array::UInt32Array>()
            .expect("pos u32 array");
        for i in 0..batch.num_rows() {
            cols.chroms.push(chrom_arr.value(i).to_string());
            cols.ids.push(id_arr.value(i).to_string());
            cols.refs.push(ref_arr.value(i).to_string());
            cols.alts.push(alt_arr.value(i).to_string());
            cols.positions.push(pos_arr.value(i));
        }
    }

    // The parquet data has already been read fully into `cols`; keeping
    // `tmp` alive until the end of the function is sufficient. Return the
    // output path for callers that want to inspect it further.
    let out = output_dir.clone();
    drop(tmp);
    (cols, out)
}

#[test]
fn convert_writes_chrx_partition_when_bim_col1_is_numeric_and_id_prefix_is_chrx() {
    let (cols, _out_dir) = run_convert_and_read("23", "chrX");
    assert_eq!(cols.chroms, vec!["chrX"; 6]);
    for id in &cols.ids {
        assert!(id.starts_with("chrX:"), "id={id} should start with chrX:");
    }
    assert!(cols.refs.iter().all(|r| r == "G"));
    assert!(cols.alts.iter().all(|a| a == "A"));
    assert_eq!(
        cols.positions,
        vec![1_000_000, 1_000_100, 1_000_200, 1_000_300, 1_000_400, 1_000_500]
    );
}

#[test]
fn convert_writes_chrx_partition_when_bim_col1_is_chr23_and_id_prefix_is_chr23() {
    let (cols, _out_dir) = run_convert_and_read("chr23", "chr23");
    assert_eq!(cols.chroms, vec!["chrX"; 6]);
    for id in &cols.ids {
        assert!(
            id.starts_with("chrX:"),
            "id={id} should be rewritten to chrX: (canonical form)"
        );
    }
}

#[test]
fn convert_writes_chrx_partition_when_bim_col1_is_bare_x() {
    let (cols, _out_dir) = run_convert_and_read("X", "X");
    assert_eq!(cols.chroms, vec!["chrX"; 6]);
    for id in &cols.ids {
        assert!(id.starts_with("chrX:"));
    }
}

/// Mirrors production BIM rows verbatim: column 1 `23`, column 2
/// `chrX:pos:X:Y`, and column 5/6 alleles that sometimes agree with column 2's
/// embedded allele order and sometimes disagree. Pins down the expected column-
/// by-column contract so a regression in any of the following would be caught:
///
/// - Partition directory is `chrom=chrX` regardless of column 1 using the
///   PLINK numeric code `23`.
/// - The `id` column preserves column 2 verbatim (never rewritten just to
///   swap allele order).
/// - The `ref` / `alt` columns use the provisional PLINK contract (A1=ALT,
///   A2=REF) from BIM columns 5 / 6, including rows where column 2's embedded
///   allele order disagrees with columns 5 / 6.
#[test]
fn convert_preserves_production_chrx_bim_format() {
    // Production-style rows: (col2 id, col5 A1, col6 A2).
    let rows: Vec<(u32, &str, &str, &str)> = vec![
        (251088, "chrX:251088:G:T", "G", "T"),
        (253255, "chrX:253255:T:C", "T", "C"),
        (253526, "chrX:253526:A:G", "G", "A"), // allele order reversed in id vs cols 5/6
        (255944, "chrX:255944:T:C", "T", "C"),
        (256307, "chrX:256307:C:T", "T", "C"), // reversed
        (256400, "chrX:256400:G:A", "G", "A"),
        (259724, "chrX:259724:G:C", "C", "G"), // reversed
    ];

    const NUM_SAMPLES: usize = 8;
    let tmp = TempDir::new().expect("temp dir");
    let stem = "prod";

    let fam = (0..NUM_SAMPLES)
        .map(|i| format!("S{:04} S{:04} 0 0 0 -9", i + 1, i + 1))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    fs::write(tmp.path().join(format!("{stem}.fam")), fam).expect("write fam");

    let bim = rows
        .iter()
        .map(|(pos, id, ref_a, alt_a)| format!("23\t{id}\t0\t{pos}\t{ref_a}\t{alt_a}"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    fs::write(tmp.path().join(format!("{stem}.bim")), bim).expect("write bim");

    let mut bed = PLINK_BED_MAGIC.to_vec();
    for _ in &rows {
        // Any genotype pattern is fine; we only check id/chrom/pos/ref/alt.
        bed.extend(encode_variant(&[0, 3, 2, 0, 3, 3, 2, 0]));
    }
    fs::write(tmp.path().join(format!("{stem}.bed")), bed).expect("write bed");

    let output_dir = tmp.path().join("out");
    fs::create_dir_all(&output_dir).expect("mkdir out");

    let source = ParquetSerializingSource::new(
        PlinkGenotypeSource::new(
            &tmp.path().join(format!("{stem}.bed")),
            &tmp.path().join(format!("{stem}.bim")),
            &tmp.path().join(format!("{stem}.fam")),
        )
        .expect("plink source"),
    );
    assert_eq!(source.get_chromosomes(), vec!["chrX".to_string()]);
    assert_eq!(source.get_variants_per_chrom("chrX"), rows.len());

    let schema = make_genotypes_schema();
    let write_options = GenotypeShardWriteOptions {
        rows_per_batch: rows.len() + 1,
        batches_per_file: 1,
        ..Default::default()
    };
    let summary = write_chrom_partitions_with_mappings(
        output_dir.to_str().expect("utf8 path"),
        "chrX",
        0,
        Arc::clone(&schema),
        &source,
        &write_options,
    )
    .expect("write chrom partitions");
    assert_eq!(summary.rows_written, rows.len());

    let part_path = output_dir.join("chrom=chrX").join("part-0.parquet");
    assert!(part_path.exists(), "expected chrom=chrX/part-0.parquet");

    let file = fs::File::open(&part_path).expect("open parquet");
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("parquet reader builder")
        .build()
        .expect("parquet reader");

    let mut out_ids = Vec::new();
    let mut out_chroms = Vec::new();
    let mut out_positions = Vec::new();
    let mut out_refs = Vec::new();
    let mut out_alts = Vec::new();
    for batch in reader {
        let batch = batch.expect("batch");
        let col = |name: &str| {
            batch
                .column_by_name(name)
                .unwrap_or_else(|| panic!("missing column {name}"))
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap_or_else(|| panic!("column {name} is not Utf8"))
                .iter()
                .map(|v| v.expect("null value").to_string())
                .collect::<Vec<_>>()
        };
        out_chroms.extend(col("chrom"));
        out_ids.extend(col("genetic_entity_id"));
        out_refs.extend(col("ref"));
        out_alts.extend(col("alt"));
        let pos_arr = batch
            .column_by_name("pos")
            .expect("pos column")
            .as_any()
            .downcast_ref::<arrow::array::UInt32Array>()
            .expect("pos u32 array");
        for i in 0..batch.num_rows() {
            out_positions.push(pos_arr.value(i));
        }
    }

    assert_eq!(out_chroms, vec!["chrX".to_string(); rows.len()]);
    let expected_ids: Vec<String> = rows.iter().map(|(_, id, _, _)| id.to_string()).collect();
    let expected_positions: Vec<u32> = rows.iter().map(|(p, _, _, _)| *p).collect();
    let expected_refs: Vec<String> = rows.iter().map(|(_, _, _, a2)| a2.to_string()).collect();
    let expected_alts: Vec<String> = rows.iter().map(|(_, _, a1, _)| a1.to_string()).collect();
    assert_eq!(
        out_ids, expected_ids,
        "id column should be BIM col 2 verbatim"
    );
    assert_eq!(out_positions, expected_positions);
    assert_eq!(
        out_refs, expected_refs,
        "ref column must reflect BIM col 6 (A2) under the provisional PLINK contract"
    );
    assert_eq!(
        out_alts, expected_alts,
        "alt column must reflect BIM col 5 (A1) under the provisional PLINK contract"
    );
}
