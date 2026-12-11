//! Integration tests for `--genotype-compression` on convert output shards.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genotype_parquet_write::{
    GenotypeColumnCompression, GenotypeShardWriteOptions,
};
use empiroar_genotype_io::parquet_utils::{
    load_genotypes_from_parquet, make_genotypes_schema, write_chrom_partitions_with_mappings,
    write_parquet_file, ParquetSerializingSource, SimulatedGenotypeSource,
};
use parquet::basic::{Compression, Encoding};
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::reader::{FileReader, SerializedFileReader};
use tempfile::TempDir;

const METADATA_COLUMNS: [&str; 5] = ["chrom", "pos", "genetic_entity_id", "ref", "alt"];

fn parquet_metadata(path: &Path) -> parquet::file::metadata::ParquetMetaData {
    let file = File::open(path).expect("open parquet");
    ParquetMetaDataReader::new()
        .parse_and_finish(&file)
        .expect("read metadata")
}

fn column_index(metadata: &parquet::file::metadata::ParquetMetaData, column: &str) -> usize {
    metadata
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|c| c.path().parts()[0] == column)
        .unwrap_or_else(|| panic!("missing column {column}"))
}

fn column_compression(path: &Path, column: &str, row_group: usize) -> Compression {
    let metadata = parquet_metadata(path);
    let idx = column_index(&metadata, column);
    metadata.row_group(row_group).column(idx).compression()
}

fn assert_zstd_codec(codec: Compression, label: &str) {
    assert!(
        matches!(codec, Compression::ZSTD(_)),
        "expected ZSTD for {label}, got {codec:?}"
    );
}

fn read_column_encodings(path: &Path) -> HashMap<String, Vec<Encoding>> {
    let file = File::open(path).expect("open parquet");
    let reader = SerializedFileReader::new(file).expect("parse parquet");
    let metadata = reader.metadata();
    let mut map: HashMap<String, Vec<Encoding>> = HashMap::new();
    for row_group in metadata.row_groups() {
        for column in row_group.columns() {
            map.entry(column.column_path().string())
                .or_default()
                .extend(column.encodings());
        }
    }
    map
}

fn assert_encoding_contains(
    encodings: &HashMap<String, Vec<Encoding>>,
    column: &str,
    expected: Encoding,
) {
    let column_encodings = encodings
        .get(column)
        .unwrap_or_else(|| panic!("column '{column}' not found in parquet metadata"));
    assert!(
        column_encodings.contains(&expected),
        "column '{column}' should include {expected:?}, got {column_encodings:?}"
    );
}

fn expected_simulated_genotypes(
    chrom: &str,
    start: usize,
    count: usize,
) -> Vec<ETXRoaringGenotype> {
    (0..count)
        .map(|i| {
            let global_index = start + i;
            let pos = 100_000 + global_index as u32;
            let variant_id = format!("{chrom}:{pos}:A:T");
            let mut hets = Bitmap::new();
            let mut encoded_homs = Bitmap::new();
            let mut missings = Bitmap::new();
            for j in 0..100u32 {
                match j % 4 {
                    1 => hets.add(j),
                    2 => encoded_homs.add(j),
                    3 => missings.add(j),
                    _ => {}
                }
            }
            ETXRoaringGenotype::from_bitmaps(
                variant_id,
                hets,
                encoded_homs,
                missings,
                empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
            )
        })
        .collect()
}

fn assert_genotypes_match(
    actual: &[ETXRoaringGenotype],
    expected: &[ETXRoaringGenotype],
    label: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{label}: row count mismatch");
    for (idx, (actual_row, expected_row)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual_row.variant_id, expected_row.variant_id,
            "{label}: variant_id mismatch at row {idx}"
        );
        assert_eq!(
            actual_row.hets, expected_row.hets,
            "{label}: hets mismatch at row {idx}"
        );
        assert_eq!(
            actual_row.encoded_homs, expected_row.encoded_homs,
            "{label}: encoded_homs mismatch at row {idx}"
        );
        assert_eq!(
            actual_row.missings, expected_row.missings,
            "{label}: missings mismatch at row {idx}"
        );
    }
}

fn write_convert_shard(base: &str, options: GenotypeShardWriteOptions) -> PathBuf {
    let schema = make_genotypes_schema();
    let source = ParquetSerializingSource::new(SimulatedGenotypeSource);
    write_chrom_partitions_with_mappings(base, "chr1", 0, schema, &source, &options)
        .expect("write shard");
    PathBuf::from(base).join("chrom=chr1/part-0.parquet")
}

fn assert_genotypes_codec(path: &Path, compression: GenotypeColumnCompression) {
    let codec = column_compression(path, "genotypes", 0);
    match compression {
        GenotypeColumnCompression::Zstd => assert_zstd_codec(codec, "genotypes"),
        GenotypeColumnCompression::Uncompressed => {
            assert_eq!(codec, Compression::UNCOMPRESSED);
        }
        GenotypeColumnCompression::Snappy => {
            assert_eq!(codec, Compression::SNAPPY);
        }
    }
}

fn assert_metadata_columns_zstd(path: &Path, row_group: usize) {
    for column in METADATA_COLUMNS {
        assert_zstd_codec(
            column_compression(path, column, row_group),
            &format!("metadata column {column}"),
        );
    }
}

#[test]
fn convert_shard_metadata_column_encodings() {
    let tmp = TempDir::new().expect("temp dir");
    let options = GenotypeShardWriteOptions {
        rows_per_batch: 5,
        batches_per_file: 1,
        genotype_compression: GenotypeColumnCompression::Zstd,
    };
    let part = write_convert_shard(tmp.path().to_str().expect("utf8"), options);
    let encodings = read_column_encodings(&part);

    assert_encoding_contains(&encodings, "pos", Encoding::DELTA_BINARY_PACKED);
    for column in ["chrom", "ref", "alt"] {
        assert_encoding_contains(&encodings, column, Encoding::RLE_DICTIONARY);
    }
    assert_zstd_codec(column_compression(&part, "genotypes", 0), "genotypes");
    for column in METADATA_COLUMNS {
        assert_zstd_codec(
            column_compression(&part, column, 0),
            &format!("metadata column {column}"),
        );
    }
}

#[test]
fn convert_shard_genotypes_column_compression_options() {
    let tmp = TempDir::new().expect("temp dir");

    for compression in [
        GenotypeColumnCompression::Zstd,
        GenotypeColumnCompression::Uncompressed,
        GenotypeColumnCompression::Snappy,
    ] {
        let out = tmp.path().join(format!("{compression}"));
        let out_str = out.to_str().expect("utf8");
        let options = GenotypeShardWriteOptions {
            rows_per_batch: 5,
            batches_per_file: 1,
            genotype_compression: compression,
        };
        let part = write_convert_shard(out_str, options);
        assert!(part.exists(), "expected output shard for {compression}");
        assert_genotypes_codec(&part, compression);
    }
}

#[test]
fn convert_shard_metadata_columns_stay_zstd_when_genotypes_codec_differs() {
    let tmp = TempDir::new().expect("temp dir");

    for compression in [
        GenotypeColumnCompression::Uncompressed,
        GenotypeColumnCompression::Snappy,
    ] {
        let out = tmp.path().join(format!("metadata_{compression}"));
        let options = GenotypeShardWriteOptions {
            rows_per_batch: 5,
            batches_per_file: 1,
            genotype_compression: compression,
        };
        let part = write_convert_shard(out.to_str().expect("utf8"), options);
        assert_genotypes_codec(&part, compression);
        assert_metadata_columns_zstd(&part, 0);
    }
}

#[test]
fn convert_shard_genotypes_round_trip_all_codecs() {
    let tmp = TempDir::new().expect("temp dir");
    let expected = expected_simulated_genotypes("chr1", 0, 5);

    for compression in [
        GenotypeColumnCompression::Zstd,
        GenotypeColumnCompression::Uncompressed,
        GenotypeColumnCompression::Snappy,
    ] {
        let out = tmp.path().join(format!("roundtrip_{compression}"));
        let options = GenotypeShardWriteOptions {
            rows_per_batch: 5,
            batches_per_file: 1,
            genotype_compression: compression,
        };
        let part = write_convert_shard(out.to_str().expect("utf8"), options);
        let loaded: Vec<_> = load_genotypes_from_parquet(&part)
            .expect("load genotypes")
            .collect();
        assert_genotypes_match(&loaded, &expected, &compression.to_string());
    }
}

#[test]
fn convert_shard_genotypes_codec_consistent_across_row_groups() {
    let tmp = TempDir::new().expect("temp dir");
    let base = tmp.path().to_str().expect("utf8");
    let schema = make_genotypes_schema();
    let source = ParquetSerializingSource::new(SimulatedGenotypeSource);
    let options = GenotypeShardWriteOptions {
        rows_per_batch: 3,
        batches_per_file: 2,
        genotype_compression: GenotypeColumnCompression::Snappy,
    };
    write_parquet_file(base, "chr1", 0, 0, schema, &source, &options).expect("write shard");
    let part = tmp.path().join("chrom=chr1/part-0.parquet");
    let metadata = parquet_metadata(&part);
    assert_eq!(
        metadata.num_row_groups(),
        2,
        "expected two row groups for batches_per_file=2"
    );

    for row_group in 0..metadata.num_row_groups() {
        assert_eq!(
            column_compression(&part, "genotypes", row_group),
            Compression::SNAPPY,
            "row group {row_group}"
        );
        assert_metadata_columns_zstd(&part, row_group);
    }

    let loaded: Vec<_> = load_genotypes_from_parquet(&part)
        .expect("load genotypes")
        .collect();
    assert_genotypes_match(
        &loaded,
        &expected_simulated_genotypes("chr1", 0, 6),
        "multi-row-group snappy",
    );
}
