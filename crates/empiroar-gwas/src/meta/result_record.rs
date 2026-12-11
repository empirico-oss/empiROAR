//! Output record type for IVW meta-analysis.
//!
//! [`MetaResult`] is the per-variant pooled summary written to the meta output
//! directory. Implements [`crate::results_repo::ArrowResultRecord`] so it
//! plugs into the same Parquet writer plumbing the GWAS path uses.

use std::error::Error;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanBuilder, Float32Builder, Float64Builder, StringBuilder, UInt16Builder,
    UInt32Builder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_parquet::{DictionaryPolicy, ParquetWriteOptions, PartitionedSchema};
use parquet::file::properties::WriterProperties;

use crate::meta::aggregator::{IVW_FE_METHOD_DESCRIPTOR, IVW_RE_DL_METHOD_DESCRIPTOR};
use crate::results_repo::ArrowResultRecord;
use empiroar_storage::partition_columns;

/// Identifier emitted in the `meta_method` column for fixed-effect IVW results.
pub const META_METHOD_IVW_FE: &str = IVW_FE_METHOD_DESCRIPTOR.method_id;
/// Identifier emitted in the `meta_method` column for DL random-effects IVW results.
pub const META_METHOD_IVW_RE_DL: &str = IVW_RE_DL_METHOD_DESCRIPTOR.method_id;

/// Per-variant pooled meta-analysis output row.
///
/// Column naming intentionally mirrors the GWAS schema where columns overlap
/// (genetic_entity_id, phenotype_id, chrom, position, n_*) so downstream tooling
/// that already consumes empiroar GWAS Parquet can read meta Parquet with minimal
/// schema awareness.
#[derive(Debug, Clone)]
pub struct MetaResult {
    pub variant_id: Arc<str>,
    pub phenotype_id: Arc<str>,
    pub chrom: Arc<str>,
    pub position: u32,
    /// Aggregator strategy id (for example [`META_METHOD_IVW_FE`] or
    /// [`META_METHOD_IVW_RE_DL`]).
    pub meta_method: &'static str,
    pub meta_beta: f32,
    pub meta_se: f32,
    pub meta_z: f32,
    pub meta_p_value: f64,
    /// Cochran heterogeneity p-value (`Q` in PLINK `.meta` output).
    pub meta_q: f64,
    /// I² heterogeneity percentage (`I` in PLINK `.meta` output).
    pub meta_i2: f64,
    /// Number of cohorts that contributed a usable beta/SE pair.
    pub n_studies: u16,
    /// Internal classification used for metadata counters.
    pub heterogeneity_status: HeterogeneityStatus,
    /// Per-cohort effect direction in declared cohort order: `+`, `-`, or `?`.
    pub direction: String,
    /// Comma-separated list of cohort ids that contributed.
    pub cohorts_included: String,
    /// Comma-joined sorted set of regression types observed across cohorts.
    pub regression_types: String,
    /// True when every contributing cohort used the same regression type. When
    /// false the pooled estimate mixes standard errors from different
    /// estimators; consumers should treat the pooled p-value with caution and
    /// consult `regression_types`.
    pub consistent_test_type: bool,
    /// Minimum of per-cohort smallest-2x2-cell counts across contributing
    /// cohorts (the worst cell observed anywhere in the meta).
    pub meta_mcc: u32,
    /// Minimum of per-cohort minor-allele counts across contributing cohorts.
    pub meta_mac: u32,
    /// Sum of per-cohort sample counts.
    pub n_samples_total: u32,
    /// Sum of per-cohort case counts (zero for QT).
    pub n_cases_total: u32,
    /// Sum of per-cohort control counts (zero for QT).
    pub n_controls_total: u32,
    /// Sum of per-cohort alt allele counts.
    pub n_alt_alleles_total: u32,
    /// Sum of per-cohort ref allele counts.
    pub n_ref_alleles_total: u32,
}

/// Heterogeneity outcome classification used for metadata counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeterogeneityStatus {
    Computed,
    UndefinedLowK,
    UndefinedInvalidNumeric,
}

/// Canonical Arrow schema for [`MetaResult`].
pub fn meta_results_schema() -> Schema {
    Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("phenotype_id", DataType::Utf8, false),
        Field::new(partition_columns::CHROM, DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("meta_method", DataType::Utf8, false),
        Field::new("meta_beta", DataType::Float32, false),
        Field::new("meta_se", DataType::Float32, false),
        Field::new("meta_z", DataType::Float32, false),
        Field::new("meta_p_value", DataType::Float64, false),
        Field::new("meta_q", DataType::Float64, false),
        Field::new("meta_i2", DataType::Float64, false),
        Field::new("n_studies", DataType::UInt16, false),
        Field::new("direction", DataType::Utf8, false),
        Field::new("cohorts_included", DataType::Utf8, false),
        Field::new("regression_types", DataType::Utf8, false),
        Field::new("consistent_test_type", DataType::Boolean, false),
        Field::new("meta_mcc", DataType::UInt32, false),
        Field::new("meta_mac", DataType::UInt32, false),
        Field::new("n_samples_total", DataType::UInt32, false),
        Field::new("n_cases_total", DataType::UInt32, false),
        Field::new("n_controls_total", DataType::UInt32, false),
        Field::new("n_alt_alleles_total", DataType::UInt32, false),
        Field::new("n_ref_alleles_total", DataType::UInt32, false),
    ])
}

/// Returns the physical Arrow schema for meta-analysis result files.
///
/// This is [`meta_results_schema`] minus the partition columns
/// (`phenotype_id`, `chrom`), which are encoded in the Hive-style directory
/// path instead of the file body. Meta results are not partitioned by
/// `sample_set_id`. Readers reconstruct the dropped columns from the path
/// using the full/logical schema returned by [`meta_results_schema`].
pub fn meta_physical_schema() -> Schema {
    (**meta_partitioned_schema().physical()).clone()
}

/// Hive partition columns for meta output, in path order. Meta is **not**
/// partitioned by `sample_set_id`: a meta result pools across sample sets, so
/// there is no single value to key on.
pub const META_PARTITION_COLUMNS: &[&str] =
    &[partition_columns::PHENOTYPE_ID, partition_columns::CHROM];

/// The meta result table: [`meta_results_schema`] split into the partition
/// columns that live in the Hive path and the columns that live in the file.
///
/// Replaces a copy of the GWAS filter body that lived here with its own
/// hand-repeated column list. Both derive the file schema from a declared
/// partition-column set, so neither can drift from it.
pub fn meta_partitioned_schema() -> PartitionedSchema {
    PartitionedSchema::from_logical(Arc::new(meta_results_schema()), META_PARTITION_COLUMNS)
        .expect("meta partition columns must all be Utf8 fields of meta_results_schema")
}

/// Parquet write options for meta output: ZSTD-3 with dictionary encoding
/// limited to the low-cardinality string columns. Mirrors
/// [`crate::results_repo::gwas_write_options`] so meta and GWAS files compress
/// alike.
///
/// The float and integer encodings are derived from the schema rather than
/// hand-listed. That is not cosmetic here: the old list of 8 integer columns
/// omitted `n_studies` (`UInt16`), so it silently got no
/// `DELTA_BINARY_PACKED`. Deriving from the schema fixes that and prevents the
/// next added column from repeating it.
pub fn meta_write_options() -> ParquetWriteOptions {
    ParquetWriteOptions::default().with_dictionary(DictionaryPolicy::OnlyColumns(
        ["meta_method", "regression_types"]
            .iter()
            .map(|c| c.to_string())
            .collect(),
    ))
}

/// Default Parquet writer properties for meta output, resolved against
/// [`meta_physical_schema`] (what these files actually contain).
pub fn default_meta_writer_props() -> WriterProperties {
    meta_write_options().build(&meta_physical_schema())
}

impl ArrowResultRecord for MetaResult {
    fn schema() -> Arc<Schema> {
        Arc::new(meta_physical_schema())
    }

    fn writer_props() -> WriterProperties {
        default_meta_writer_props()
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        if records.is_empty() {
            return Err("Cannot create meta record batch from empty results".into());
        }

        let n = records.len();
        let mut variant_id = StringBuilder::with_capacity(n, n * 24);
        let mut position = UInt32Builder::with_capacity(n);
        let mut meta_method = StringBuilder::with_capacity(n, n * 8);
        let mut meta_beta = Float32Builder::with_capacity(n);
        let mut meta_se = Float32Builder::with_capacity(n);
        let mut meta_z = Float32Builder::with_capacity(n);
        let mut meta_p_value = Float64Builder::with_capacity(n);
        let mut meta_q = Float64Builder::with_capacity(n);
        let mut meta_i2 = Float64Builder::with_capacity(n);
        let mut n_studies = UInt16Builder::with_capacity(n);
        let mut direction = StringBuilder::with_capacity(n, n * 8);
        let mut cohorts_included = StringBuilder::with_capacity(n, n * 16);
        let mut regression_types = StringBuilder::with_capacity(n, n * 16);
        let mut consistent_test_type = BooleanBuilder::with_capacity(n);
        let mut meta_mcc = UInt32Builder::with_capacity(n);
        let mut meta_mac = UInt32Builder::with_capacity(n);
        let mut n_samples_total = UInt32Builder::with_capacity(n);
        let mut n_cases_total = UInt32Builder::with_capacity(n);
        let mut n_controls_total = UInt32Builder::with_capacity(n);
        let mut n_alt_alleles_total = UInt32Builder::with_capacity(n);
        let mut n_ref_alleles_total = UInt32Builder::with_capacity(n);

        for r in records {
            variant_id.append_value(r.variant_id.as_ref());
            position.append_value(r.position);
            meta_method.append_value(r.meta_method);
            meta_beta.append_value(r.meta_beta);
            meta_se.append_value(r.meta_se);
            meta_z.append_value(r.meta_z);
            meta_p_value.append_value(r.meta_p_value);
            meta_q.append_value(r.meta_q);
            meta_i2.append_value(r.meta_i2);
            n_studies.append_value(r.n_studies);
            direction.append_value(&r.direction);
            cohorts_included.append_value(&r.cohorts_included);
            regression_types.append_value(&r.regression_types);
            consistent_test_type.append_value(r.consistent_test_type);
            meta_mcc.append_value(r.meta_mcc);
            meta_mac.append_value(r.meta_mac);
            n_samples_total.append_value(r.n_samples_total);
            n_cases_total.append_value(r.n_cases_total);
            n_controls_total.append_value(r.n_controls_total);
            n_alt_alleles_total.append_value(r.n_alt_alleles_total);
            n_ref_alleles_total.append_value(r.n_ref_alleles_total);
        }

        let arrays: Vec<ArrayRef> = vec![
            Arc::new(variant_id.finish()),
            Arc::new(position.finish()),
            Arc::new(meta_method.finish()),
            Arc::new(meta_beta.finish()),
            Arc::new(meta_se.finish()),
            Arc::new(meta_z.finish()),
            Arc::new(meta_p_value.finish()),
            Arc::new(meta_q.finish()),
            Arc::new(meta_i2.finish()),
            Arc::new(n_studies.finish()),
            Arc::new(direction.finish()),
            Arc::new(cohorts_included.finish()),
            Arc::new(regression_types.finish()),
            Arc::new(consistent_test_type.finish()),
            Arc::new(meta_mcc.finish()),
            Arc::new(meta_mac.finish()),
            Arc::new(n_samples_total.finish()),
            Arc::new(n_cases_total.finish()),
            Arc::new(n_controls_total.finish()),
            Arc::new(n_alt_alleles_total.finish()),
            Arc::new(n_ref_alleles_total.finish()),
        ];

        let temp_schema = Arc::new(schema.clone());
        Ok(RecordBatch::try_new(temp_schema, arrays)?)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        match column {
            partition_columns::PHENOTYPE_ID => Some(self.phenotype_id.as_ref()),
            partition_columns::CHROM => Some(self.chrom.as_ref()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_result() -> MetaResult {
        MetaResult {
            variant_id: Arc::from("chr1:1:A:G"),
            phenotype_id: Arc::from("phe"),
            chrom: Arc::from("chr1"),
            position: 1,
            meta_method: META_METHOD_IVW_FE,
            meta_beta: 0.123,
            meta_se: 0.05,
            meta_z: 0.123 / 0.05,
            meta_p_value: 0.0137,
            meta_q: 0.42,
            meta_i2: 12.5,
            n_studies: 2,
            heterogeneity_status: HeterogeneityStatus::Computed,
            direction: "+-".to_string(),
            cohorts_included: "pop1,pop2".to_string(),
            regression_types: "ScoreTest".to_string(),
            consistent_test_type: true,
            meta_mcc: 5,
            meta_mac: 500,
            n_samples_total: 10_000,
            n_cases_total: 1_000,
            n_controls_total: 9_000,
            n_alt_alleles_total: 500,
            n_ref_alleles_total: 19_500,
        }
    }

    #[test]
    fn schema_has_expected_columns_in_order() {
        let s = meta_results_schema();
        let names: Vec<&str> = s.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(
            names,
            vec![
                "genetic_entity_id",
                "phenotype_id",
                partition_columns::CHROM,
                "position",
                "meta_method",
                "meta_beta",
                "meta_se",
                "meta_z",
                "meta_p_value",
                "meta_q",
                "meta_i2",
                "n_studies",
                "direction",
                "cohorts_included",
                "regression_types",
                "consistent_test_type",
                "meta_mcc",
                "meta_mac",
                "n_samples_total",
                "n_cases_total",
                "n_controls_total",
                "n_alt_alleles_total",
                "n_ref_alleles_total",
            ]
        );
    }

    #[test]
    fn physical_schema_drops_partition_columns_but_keeps_the_rest_in_order() {
        // The physical schema is what actually lands on disk: it must omit
        // phenotype_id/chrom (encoded in the directory path instead) while
        // preserving the order of every other logical column.
        let logical = meta_results_schema();
        let physical = meta_physical_schema();

        let expected: Vec<&str> = logical
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .filter(|name| *name != "phenotype_id" && *name != partition_columns::CHROM)
            .collect();
        let actual: Vec<&str> = physical
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();

        assert_eq!(actual, expected);
        assert_eq!(physical.fields().len(), logical.fields().len() - 2);
    }

    #[test]
    fn populate_record_batch_round_trips_one_row() {
        // The positional builder always materializes the physical (in-file)
        // column set, regardless of which schema variant is passed in, so
        // exercise it against `meta_physical_schema()` -- the schema that
        // actually matches what the writer produces on disk.
        let r = sample_result();
        let s = meta_physical_schema();
        let batch =
            MetaResult::populate_record_batch(std::slice::from_ref(&r), &s).expect("build batch");
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.num_columns(), s.fields().len());
    }

    /// The positional builder must stay in lockstep with `MetaResult::schema()`.
    /// Adding a column to one side and not the other is otherwise caught only
    /// at write time.
    #[test]
    fn meta_result_batch_matches_its_declared_schema() {
        empiroar_results::verify_schema_alignment(std::slice::from_ref(&sample_result()))
            .expect("MetaResult must materialize its declared schema");
    }

    #[test]
    fn populate_record_batch_rejects_empty() {
        let s = meta_physical_schema();
        let err = MetaResult::populate_record_batch(&[], &s).unwrap_err();
        assert!(err.to_string().contains("empty"));
    }

    #[test]
    fn partition_value_returns_phenotype_and_chrom() {
        let r = sample_result();
        assert_eq!(
            r.partition_value(partition_columns::PHENOTYPE_ID),
            Some("phe")
        );
        assert_eq!(r.partition_value(partition_columns::CHROM), Some("chr1"));
        assert_eq!(r.partition_value(partition_columns::SAMPLE_SET_ID), None);

        // And derived from the table, so a column added to
        // `META_PARTITION_COLUMNS` without a match arm fails here rather than at
        // write time.
        for column in meta_partitioned_schema().partition_columns() {
            assert!(
                r.partition_value(column).is_some(),
                "no partition_value arm for declared column {column}"
            );
        }
    }

    /// The old hand-written `INT_DELTA_COLS` list held 8 names and omitted
    /// `n_studies`, so that column silently got no `DELTA_BINARY_PACKED`.
    /// Deriving encodings from the schema fixes it. This is the concrete payoff
    /// of schema-derived encodings, so it is pinned by name.
    #[test]
    fn n_studies_now_gets_the_integer_encoding_the_hand_list_omitted() {
        use parquet::basic::Encoding;
        use parquet::schema::types::ColumnPath;

        let props = default_meta_writer_props();
        assert_eq!(
            props.encoding(&ColumnPath::from(vec!["n_studies".to_string()])),
            Some(Encoding::DELTA_BINARY_PACKED),
            "n_studies is a UInt16 column and was missing from the old list of 8"
        );
    }

    /// Every numeric column in the physical schema gets its derived encoding,
    /// driven off the schema so a new column is covered without editing this.
    #[test]
    fn every_numeric_meta_column_gets_its_derived_encoding() {
        use parquet::basic::Encoding;
        use parquet::schema::types::ColumnPath;

        let schema = meta_physical_schema();
        let props = default_meta_writer_props();
        let mut floats = 0;
        let mut ints = 0;
        for field in schema.fields() {
            let expected = match field.data_type() {
                DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                    floats += 1;
                    Encoding::BYTE_STREAM_SPLIT
                }
                DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64 => {
                    ints += 1;
                    Encoding::DELTA_BINARY_PACKED
                }
                _ => continue,
            };
            assert_eq!(
                props.encoding(&ColumnPath::from(vec![field.name().to_string()])),
                Some(expected),
                "column '{}'",
                field.name()
            );
        }
        assert_eq!(floats, 6, "meta float column count");
        // 8 from the old hand list plus `n_studies`, which it missed.
        assert_eq!(ints, 9, "meta integer column count");
    }

    /// Meta pools across sample sets, so it must not partition by
    /// `sample_set_id` — and its physical schema must keep `genetic_entity_id`
    /// while dropping only the two path columns, field for field.
    #[test]
    fn meta_partitioned_schema_excludes_sample_set_id() {
        use empiroar_storage::partition_columns;

        let table = meta_partitioned_schema();
        assert_eq!(
            table.partition_columns(),
            [partition_columns::PHENOTYPE_ID, partition_columns::CHROM]
        );
        assert!(
            !table
                .partition_columns()
                .contains(&partition_columns::SAMPLE_SET_ID.to_string()),
            "a meta result pools across sample sets, so there is no single value to key on"
        );

        let logical = meta_results_schema();
        let expected: Vec<_> = logical
            .fields()
            .iter()
            .filter(|f| !META_PARTITION_COLUMNS.contains(&f.name().as_str()))
            .collect();
        let physical = meta_physical_schema();
        assert_eq!(physical.fields().len(), expected.len());
        for (actual, expected) in physical.fields().iter().zip(expected) {
            assert_eq!(actual, expected, "field must survive the projection intact");
        }
    }

    #[test]
    fn meta_compression_matches_gwas_at_zstd_three() {
        use parquet::basic::{Compression, ZstdLevel};
        use parquet::schema::types::ColumnPath;

        assert_eq!(
            default_meta_writer_props()
                .compression(&ColumnPath::from(vec!["meta_beta".to_string()])),
            Compression::ZSTD(ZstdLevel::try_new(3).expect("level 3 is valid"))
        );
    }
}
