//! Writer properties old Spark vectorized readers accept.
//!
//! The only builder. SNAPPY, dictionary off, PLAIN on every float and integer,
//! page statistics on. `ParquetWriteOptions::build` still derives
//! `BYTE_STREAM_SPLIT` and `DELTA_BINARY_PACKED`; the overrides below replace
//! those derivations. Building the properties by hand would skip a later
//! change to that derivation and silently diverge from the rest of the writers.

use arrow::datatypes::{DataType, Schema};
use empiroar_parquet::{DictionaryPolicy, ParquetCompression, ParquetWriteOptions};
use parquet::basic::Encoding;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

/// Properties for one output file. `schema` is the in-file schema.
///
/// `row_group_rows` is also the part-file roll cap. One part then holds one
/// row group at the cap, so a roll is visible as a file boundary rather than
/// as a hidden group inside a file that already closed.
pub fn spark_safe_writer_props(schema: &Schema, row_group_rows: usize) -> WriterProperties {
    let mut options = ParquetWriteOptions::default()
        .with_compression(ParquetCompression::Snappy)
        .with_dictionary(DictionaryPolicy::None)
        .with_statistics(EnabledStatistics::Page)
        .with_max_row_group_size(row_group_rows.max(1));
    for field in schema.fields() {
        if is_plain_numeric(field.data_type()) {
            options = options.with_encoding_override(field.name(), Encoding::PLAIN);
        }
    }
    options.build(schema)
}

fn is_plain_numeric(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    )
}
