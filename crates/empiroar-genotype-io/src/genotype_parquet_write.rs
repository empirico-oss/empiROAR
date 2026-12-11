//! Genotype shard Parquet write configuration (layout + `genotypes` column compression).

use std::fmt;
use std::str::FromStr;

use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::properties::WriterProperties;
use parquet::schema::types::ColumnPath;
use serde::{Deserialize, Serialize};

/// Default row-group size for genotype shard parquet files.
pub const DEFAULT_ROWS_PER_BATCH: usize = 1000;

/// Default number of row groups per genotype shard parquet file.
pub const DEFAULT_BATCHES_PER_FILE: usize = 10;

/// Default ZSTD compression level for genotype shard metadata columns and for
/// the `genotypes` column when `GenotypeColumnCompression::Zstd` is selected.
pub const DEFAULT_GENOTYPE_ZSTD_LEVEL: i32 = 3;

fn default_genotype_zstd_compression() -> Compression {
    Compression::ZSTD(
        ZstdLevel::try_new(DEFAULT_GENOTYPE_ZSTD_LEVEL).expect("valid default ZSTD level"),
    )
}

/// Parquet compression for the `genotypes` binary column in genotype shard files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GenotypeColumnCompression {
    #[default]
    Zstd,
    Uncompressed,
    Snappy,
}

impl GenotypeColumnCompression {
    #[inline]
    pub fn to_parquet_compression(self) -> Compression {
        match self {
            Self::Zstd => default_genotype_zstd_compression(),
            Self::Uncompressed => Compression::UNCOMPRESSED,
            Self::Snappy => Compression::SNAPPY,
        }
    }
}

impl fmt::Display for GenotypeColumnCompression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Zstd => "zstd",
            Self::Uncompressed => "uncompressed",
            Self::Snappy => "snappy",
        })
    }
}

impl FromStr for GenotypeColumnCompression {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "zstd" => Ok(Self::Zstd),
            "uncompressed" => Ok(Self::Uncompressed),
            "snappy" => Ok(Self::Snappy),
            _ => Err(format!(
                "Invalid genotype compression: '{s}'. Valid options: zstd, uncompressed, snappy"
            )),
        }
    }
}

/// Layout and compression settings for writing genotype shard parquet files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenotypeShardWriteOptions {
    pub rows_per_batch: usize,
    pub batches_per_file: usize,
    pub genotype_compression: GenotypeColumnCompression,
}

impl Default for GenotypeShardWriteOptions {
    fn default() -> Self {
        Self {
            rows_per_batch: DEFAULT_ROWS_PER_BATCH,
            batches_per_file: DEFAULT_BATCHES_PER_FILE,
            genotype_compression: GenotypeColumnCompression::default(),
        }
    }
}

impl GenotypeShardWriteOptions {
    /// Build Parquet writer properties once per output file / writer session.
    pub fn writer_properties(self) -> WriterProperties {
        let genotype_compression = self.genotype_compression.to_parquet_compression();
        WriterProperties::builder()
            .set_compression(default_genotype_zstd_compression())
            .set_dictionary_enabled(false)
            .set_max_row_group_row_count(Some(self.rows_per_batch))
            .set_column_compression(
                ColumnPath::new(vec!["genotypes".to_string()]),
                genotype_compression,
            )
            .set_column_encoding(
                ColumnPath::new(vec!["pos".to_string()]),
                Encoding::DELTA_BINARY_PACKED,
            )
            .set_column_dictionary_enabled(ColumnPath::new(vec!["chrom".to_string()]), true)
            .set_column_dictionary_enabled(ColumnPath::new(vec!["ref".to_string()]), true)
            .set_column_dictionary_enabled(ColumnPath::new(vec!["alt".to_string()]), true)
            .build()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::file::metadata::ParquetMetaDataReader;
    use std::fs::File;
    use std::sync::Arc;

    use arrow::array::{BinaryArray, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use tempfile::TempDir;

    #[test]
    fn genotype_compression_display_from_str_round_trip() {
        for (s, expected) in [
            ("zstd", GenotypeColumnCompression::Zstd),
            ("uncompressed", GenotypeColumnCompression::Uncompressed),
            ("snappy", GenotypeColumnCompression::Snappy),
        ] {
            let parsed: GenotypeColumnCompression = s.parse().expect("parse");
            assert_eq!(parsed, expected);
            assert_eq!(parsed.to_string(), s);
        }
    }

    #[test]
    fn genotype_compression_from_str_rejects_invalid_values() {
        for invalid in ["", "gzip", "lz4", "zst", "unknown", "none", "ZSTD"] {
            let err = invalid
                .parse::<GenotypeColumnCompression>()
                .expect_err("expected parse failure");
            assert!(
                err.contains("Invalid genotype compression"),
                "unexpected error for {invalid:?}: {err}"
            );
        }
    }

    #[test]
    fn zstd_compression_uses_default_level() {
        let codec = GenotypeColumnCompression::Zstd.to_parquet_compression();
        assert_eq!(codec, default_genotype_zstd_compression());
        if let Compression::ZSTD(level) = codec {
            assert_eq!(level.compression_level(), DEFAULT_GENOTYPE_ZSTD_LEVEL);
        } else {
            panic!("expected ZSTD codec");
        }
    }

    #[test]
    fn writer_properties_genotypes_column_compression() -> Result<(), Box<dyn std::error::Error>> {
        let temp_dir = TempDir::new()?;
        let schema = Arc::new(Schema::new(vec![
            Field::new("chrom", DataType::Utf8, false),
            Field::new("pos", DataType::UInt32, false),
            Field::new("id", DataType::Utf8, false),
            Field::new("ref", DataType::Utf8, false),
            Field::new("alt", DataType::Utf8, false),
            Field::new("genotypes", DataType::Binary, false),
        ]));

        for compression in [
            GenotypeColumnCompression::Zstd,
            GenotypeColumnCompression::Uncompressed,
            GenotypeColumnCompression::Snappy,
        ] {
            let options = GenotypeShardWriteOptions {
                rows_per_batch: 10,
                batches_per_file: 1,
                genotype_compression: compression,
            };
            let props = options.writer_properties();

            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from(vec!["chr1"])),
                    Arc::new(UInt32Array::from(vec![100u32])),
                    Arc::new(StringArray::from(vec!["rs1"])),
                    Arc::new(StringArray::from(vec!["A"])),
                    Arc::new(StringArray::from(vec!["G"])),
                    Arc::new(BinaryArray::from(vec![b"\x01\x02\x03".as_slice()])),
                ],
            )?;

            let path = temp_dir
                .path()
                .join(format!("genotypes_{compression:?}.parquet"));
            {
                let file = File::create(&path)?;
                let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props))?;
                writer.write(&batch)?;
                writer.close()?;
            }

            let file = File::open(&path)?;
            let metadata = ParquetMetaDataReader::new().parse_and_finish(&file)?;
            let row_group = metadata.row_group(0);
            let genotypes_idx = metadata
                .file_metadata()
                .schema_descr()
                .columns()
                .iter()
                .position(|c| c.path().parts()[0] == "genotypes")
                .expect("genotypes column");
            let column_codec = row_group.column(genotypes_idx).compression();

            match compression {
                GenotypeColumnCompression::Zstd => {
                    assert!(matches!(column_codec, Compression::ZSTD(_)));
                }
                GenotypeColumnCompression::Uncompressed => {
                    assert_eq!(column_codec, Compression::UNCOMPRESSED);
                }
                GenotypeColumnCompression::Snappy => {
                    assert_eq!(column_codec, Compression::SNAPPY);
                }
            }

            if compression != GenotypeColumnCompression::Zstd {
                for column in ["chrom", "pos", "id", "ref", "alt"] {
                    let idx = metadata
                        .file_metadata()
                        .schema_descr()
                        .columns()
                        .iter()
                        .position(|c| c.path().parts()[0] == column)
                        .unwrap_or_else(|| panic!("{column} column"));
                    let metadata_codec = row_group.column(idx).compression();
                    assert!(
                        matches!(metadata_codec, Compression::ZSTD(_)),
                        "expected metadata column {column} to stay ZSTD when genotypes is {compression:?}, got {metadata_codec:?}"
                    );
                }
            }
        }

        Ok(())
    }
}
