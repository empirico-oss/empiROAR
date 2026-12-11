//! [`ParquetWriteOptions`] — the one configurable surface every empiroar
//! parquet write site shares.
//!
//! Two things motivate it. First, seven production write sites inherited
//! parquet-rs' `UNCOMPRESSED` default simply by passing `None` for writer
//! properties. Second, the sites that *did* tune encodings hand-transcribed
//! the same recipe by listing column names literally, so adding a column
//! silently opted it out of tuning. [`ParquetWriteOptions::build`] takes the
//! Arrow schema and derives per-column encodings from it, which fixes both.

use arrow::datatypes::{DataType, Schema};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::errors::ParquetError;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::schema::types::ColumnPath;

/// Compression codec for a parquet file.
///
/// A closed set: the codecs empiroar readers (arrow-rs, polars, Spark) can all
/// decode. Deliberately not a passthrough of `parquet::basic::Compression`,
/// which includes codecs with awkward cross-tool support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParquetCompression {
    /// No compression. parquet-rs' own default; almost never what we want.
    Uncompressed,
    /// Snappy: fastest, weakest ratio.
    Snappy,
    /// LZ4 in the `LZ4_RAW` framing, which is the interoperable variant.
    Lz4,
    /// ZSTD at the given level.
    Zstd(ZstdLevel),
}

impl ParquetCompression {
    /// The workspace default ZSTD level. Chosen because the tuned GWAS, meta,
    /// WGR, and genotype-shard writers all independently settled on 3.
    pub const DEFAULT_ZSTD_LEVEL: i32 = 3;

    /// ZSTD at `level`, rejecting levels outside zstd's valid range.
    pub fn zstd(level: i32) -> Result<Self, ParquetError> {
        Ok(ParquetCompression::Zstd(ZstdLevel::try_new(level)?))
    }

    /// The corresponding parquet-rs codec.
    pub fn to_parquet(self) -> Compression {
        match self {
            ParquetCompression::Uncompressed => Compression::UNCOMPRESSED,
            ParquetCompression::Snappy => Compression::SNAPPY,
            ParquetCompression::Lz4 => Compression::LZ4_RAW,
            ParquetCompression::Zstd(level) => Compression::ZSTD(level),
        }
    }
}

impl Default for ParquetCompression {
    fn default() -> Self {
        ParquetCompression::Zstd(
            ZstdLevel::try_new(Self::DEFAULT_ZSTD_LEVEL).expect("level 3 is a valid ZSTD level"),
        )
    }
}

/// Which columns get dictionary encoding.
///
/// There is no honest "auto" here: dictionary benefit depends on cardinality,
/// which cannot be derived from an Arrow type. A site with no cardinality
/// knowledge should keep [`DictionaryPolicy::AllColumns`]; a site with a tuned
/// allowlist states it with [`DictionaryPolicy::OnlyColumns`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DictionaryPolicy {
    /// parquet-rs' default: dictionary encoding attempted for every column.
    #[default]
    AllColumns,
    /// Disable globally, re-enable only for these columns. The recipe the
    /// hand-tuned GWAS / meta / genotype-shard builders all use.
    OnlyColumns(Vec<String>),
    /// Disable everywhere.
    None,
}

/// Compression, dictionary, and encoding policy for a parquet write.
///
/// `Default` is ZSTD-3, dictionary on for every column, encodings derived from
/// the schema, and parquet-rs' default row-group size.
#[derive(Debug, Clone, Default)]
pub struct ParquetWriteOptions {
    pub compression: ParquetCompression,
    pub dictionary: DictionaryPolicy,
    /// Explicit per-column encodings. Applied after the schema-derived
    /// encodings, so an override wins.
    ///
    /// `PLAIN_DICTIONARY` / `RLE_DICTIONARY` are not valid here — parquet-rs
    /// treats a column encoding as the *fallback* for when dictionary encoding
    /// overflows, and panics if that fallback is itself a dictionary encoding.
    /// Use [`DictionaryPolicy`] instead; entries naming them are skipped with a
    /// warning.
    pub encoding_overrides: Vec<(String, Encoding)>,
    /// Rows per row group. `None` keeps parquet-rs' default.
    pub max_row_group_size: Option<usize>,
    /// Which statistics to write. `None` keeps parquet-rs' `Page` default.
    ///
    /// Only worth setting away from the default for a file nothing will ever
    /// query — a throwaway intermediate. Statistics are what make row-group
    /// predicate pushdown possible, so disabling them on durable output silently
    /// removes a read optimization the readers rely on.
    pub statistics: Option<EnabledStatistics>,
}

impl ParquetWriteOptions {
    /// Build writer properties for a concrete Arrow schema.
    ///
    /// Per-column encodings are derived from the schema rather than from a
    /// hand-maintained column list:
    ///
    /// - `Float16` / `Float32` / `Float64` → `BYTE_STREAM_SPLIT`
    /// - signed and unsigned integers → `DELTA_BINARY_PACKED`
    /// - everything else → parquet-rs' default for the physical type
    ///
    /// Then [`Self::encoding_overrides`] and [`Self::dictionary`] are applied on
    /// top. A new column of an already-covered type is therefore tuned by
    /// default instead of silently untuned.
    ///
    /// Statistics default to parquet-rs' `EnabledStatistics::Page`: the
    /// conditional-GWAS per-round reader documents predicate pushdown on
    /// row-group statistics, and that claim rests on this default. Only
    /// [`Self::statistics`] overrides it, and only a throwaway intermediate
    /// should.
    pub fn build(&self, schema: &Schema) -> WriterProperties {
        let mut builder =
            WriterProperties::builder().set_compression(self.compression.to_parquet());

        if let Some(size) = self.max_row_group_size {
            builder = builder.set_max_row_group_row_count(Some(size));
        }

        if let Some(statistics) = self.statistics {
            builder = builder.set_statistics_enabled(statistics);
        }

        for field in schema.fields() {
            if let Some(encoding) = derived_encoding(field.data_type()) {
                builder = builder
                    .set_column_encoding(ColumnPath::new(vec![field.name().clone()]), encoding);
            }
        }

        for (column, encoding) in &self.encoding_overrides {
            if is_dictionary_encoding(*encoding) {
                debug_assert!(
                    false,
                    "encoding override for '{column}' is a dictionary encoding; use DictionaryPolicy"
                );
                log::warn!(
                    "Ignoring encoding override {encoding} for column '{column}': dictionary \
                     encodings cannot be used as a fallback encoding; use DictionaryPolicy"
                );
                continue;
            }
            builder = builder.set_column_encoding(ColumnPath::new(vec![column.clone()]), *encoding);
        }

        match &self.dictionary {
            DictionaryPolicy::AllColumns => {}
            DictionaryPolicy::None => builder = builder.set_dictionary_enabled(false),
            DictionaryPolicy::OnlyColumns(columns) => {
                builder = builder.set_dictionary_enabled(false);
                for column in columns {
                    builder = builder
                        .set_column_dictionary_enabled(ColumnPath::new(vec![column.clone()]), true);
                }
            }
        }

        builder.build()
    }

    pub fn with_compression(mut self, compression: ParquetCompression) -> Self {
        self.compression = compression;
        self
    }

    pub fn with_dictionary(mut self, dictionary: DictionaryPolicy) -> Self {
        self.dictionary = dictionary;
        self
    }

    pub fn with_encoding_override(mut self, column: &str, encoding: Encoding) -> Self {
        self.encoding_overrides.push((column.to_string(), encoding));
        self
    }

    pub fn with_max_row_group_size(mut self, rows: usize) -> Self {
        self.max_row_group_size = Some(rows);
        self
    }

    /// Override which statistics are written.
    ///
    /// Reach for this only when the file is a throwaway intermediate nothing will
    /// query; see the field docs on [`Self::statistics`].
    pub fn with_statistics(mut self, statistics: EnabledStatistics) -> Self {
        self.statistics = Some(statistics);
        self
    }
}

/// Encoding implied by an Arrow data type, or `None` to keep parquet-rs' default.
fn derived_encoding(data_type: &DataType) -> Option<Encoding> {
    match data_type {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => {
            Some(Encoding::BYTE_STREAM_SPLIT)
        }
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => Some(Encoding::DELTA_BINARY_PACKED),
        _ => None,
    }
}

fn is_dictionary_encoding(encoding: Encoding) -> bool {
    matches!(
        encoding,
        Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Field;
    use std::sync::Arc;

    fn mixed_schema() -> Schema {
        Schema::new(vec![
            Field::new("variant_id", DataType::Utf8, false),
            Field::new("position", DataType::UInt32, false),
            Field::new("count", DataType::Int64, true),
            Field::new("beta", DataType::Float64, false),
            Field::new("score", DataType::Float32, true),
            Field::new("passed", DataType::Boolean, false),
        ])
    }

    fn path(column: &str) -> ColumnPath {
        ColumnPath::new(vec![column.to_string()])
    }

    #[test]
    fn default_is_zstd_3_with_dictionary_on_every_column() {
        let options = ParquetWriteOptions::default();
        assert_eq!(
            options.compression,
            ParquetCompression::Zstd(ZstdLevel::try_new(3).unwrap())
        );
        assert_eq!(options.dictionary, DictionaryPolicy::AllColumns);

        let props = options.build(&mixed_schema());
        assert_eq!(
            props.compression(&path("beta")),
            Compression::ZSTD(ZstdLevel::try_new(3).unwrap())
        );
        assert!(props.dictionary_enabled(&path("variant_id")));
    }

    #[test]
    fn encodings_are_derived_from_the_schema() {
        let props = ParquetWriteOptions::default().build(&mixed_schema());

        assert_eq!(
            props.encoding(&path("beta")),
            Some(Encoding::BYTE_STREAM_SPLIT)
        );
        assert_eq!(
            props.encoding(&path("score")),
            Some(Encoding::BYTE_STREAM_SPLIT)
        );
        assert_eq!(
            props.encoding(&path("position")),
            Some(Encoding::DELTA_BINARY_PACKED)
        );
        assert_eq!(
            props.encoding(&path("count")),
            Some(Encoding::DELTA_BINARY_PACKED)
        );
        // Types with no clear win keep the parquet default.
        assert_eq!(props.encoding(&path("variant_id")), None);
        assert_eq!(props.encoding(&path("passed")), None);
    }

    #[test]
    fn a_new_float_column_is_tuned_without_touching_any_column_list() {
        // The drift this whole type exists to prevent: adding a column must not
        // require editing a hand-maintained encoding list.
        let mut fields: Vec<Field> = mixed_schema()
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect();
        fields.push(Field::new("newly_added_stat", DataType::Float64, true));
        let props = ParquetWriteOptions::default().build(&Schema::new(fields));

        assert_eq!(
            props.encoding(&path("newly_added_stat")),
            Some(Encoding::BYTE_STREAM_SPLIT)
        );
    }

    #[test]
    fn explicit_override_wins_over_derived_encoding() {
        let props = ParquetWriteOptions::default()
            .with_encoding_override("beta", Encoding::PLAIN)
            .build(&mixed_schema());

        assert_eq!(props.encoding(&path("beta")), Some(Encoding::PLAIN));
        assert_eq!(
            props.encoding(&path("score")),
            Some(Encoding::BYTE_STREAM_SPLIT),
            "other columns keep their derived encoding"
        );
    }

    #[test]
    fn dictionary_only_columns_reproduces_the_hand_tuned_recipe() {
        let props = ParquetWriteOptions::default()
            .with_dictionary(DictionaryPolicy::OnlyColumns(
                vec!["variant_id".to_string()],
            ))
            .build(&mixed_schema());

        assert!(props.dictionary_enabled(&path("variant_id")));
        assert!(!props.dictionary_enabled(&path("beta")));
        assert!(!props.dictionary_enabled(&path("passed")));
    }

    #[test]
    fn dictionary_none_disables_everywhere() {
        let props = ParquetWriteOptions::default()
            .with_dictionary(DictionaryPolicy::None)
            .build(&mixed_schema());

        assert!(!props.dictionary_enabled(&path("variant_id")));
        assert!(!props.dictionary_enabled(&path("beta")));
    }

    #[test]
    fn compression_and_row_group_size_are_configurable() {
        let props = ParquetWriteOptions::default()
            .with_compression(ParquetCompression::Uncompressed)
            .with_max_row_group_size(64)
            .build(&mixed_schema());

        assert_eq!(props.compression(&path("beta")), Compression::UNCOMPRESSED);
        assert_eq!(props.max_row_group_row_count(), Some(64));
    }

    #[test]
    fn zstd_rejects_out_of_range_levels() {
        assert!(ParquetCompression::zstd(3).is_ok());
        assert!(ParquetCompression::zstd(0).is_err());
        assert!(ParquetCompression::zstd(99).is_err());
    }

    /// The override exists for throwaway intermediates (the staging repository's
    /// per-batch local files). Pinned in both directions: the default below must
    /// stay `Page`, and an explicit `None` must actually reach the properties --
    /// silently ignoring it would leave staging paying for statistics nothing
    /// reads.
    #[test]
    fn statistics_can_be_disabled_for_a_throwaway_intermediate() {
        use parquet::file::properties::EnabledStatistics;
        let props = ParquetWriteOptions::default()
            .with_statistics(EnabledStatistics::None)
            .build(&mixed_schema());
        assert_eq!(
            props.statistics_enabled(&path("beta")),
            EnabledStatistics::None
        );
    }

    #[test]
    fn statistics_stay_at_the_page_default() {
        // `per_round_parquet.rs` documents predicate pushdown on row-group
        // statistics; that claim rests on this default, so pin it here.
        use parquet::file::properties::EnabledStatistics;
        let props = ParquetWriteOptions::default().build(&mixed_schema());
        assert_eq!(
            props.statistics_enabled(&path("beta")),
            EnabledStatistics::Page
        );
    }

    #[test]
    fn nested_schemas_are_left_to_parquet_defaults() {
        // Derivation is name-keyed and top-level only; a struct column's
        // children keep parquet defaults rather than getting a bogus
        // single-element ColumnPath.
        let schema = Schema::new(vec![Field::new(
            "nested",
            DataType::Struct(vec![Arc::new(Field::new("inner", DataType::Float64, false))].into()),
            false,
        )]);
        let props = ParquetWriteOptions::default().build(&schema);
        assert_eq!(props.encoding(&path("nested")), None);
    }
}
