//! Arrow schema for genotype variant parquet files.

use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Schema};

/// Schema for genotype variant data
pub fn make_genotypes_schema() -> Arc<Schema> {
    use crate::parquet_utils::variant_info::info_struct_field;

    Arc::new(Schema::new(vec![
        Field::new("chrom", DataType::Utf8, false),
        Field::new("pos", DataType::UInt32, false),
        Field::new(
            crate::parquet_utils::genotype_source::GENETIC_ENTITY_ID_COLUMN,
            DataType::Utf8,
            false,
        ),
        Field::new("ref", DataType::Utf8, false),
        Field::new("alt", DataType::Utf8, false),
        Field::new("encoded_allele_is_alt", DataType::Boolean, false),
        Field::new("encoded_allele_flip", DataType::Boolean, false),
        info_struct_field(),
        Field::new("genotypes", DataType::Binary, false),
    ]))
}
