//! SuSiEx result tables.
//!
//! Four tables under `<output>/<table>/phenotype_id=<id>/part-NNNN.parquet`:
//! - `credible_sets`: one row per kept credible set (the reference `.summary`),
//!   with each sample set's post-hoc probability, smallest p-value and lead
//!   variant GWAS row in list columns aligned to `sample_set_ids`;
//! - `cs_variants`: one row per credible-set member and sample set (the
//!   reference `.cs`, with each sample set's GWAS row and allele counts);
//! - `variant_ancestry`: one row per model variant and sample set, the same
//!   per-sample-set columns for every variant the model saw;
//! - `variant_ancestry_lbf`: one row per set, model variant and sample set (the
//!   reference `.snp`, long format).
//!
//! `phenotype_id` is the Hive path key, so it is on the logical schema and off
//! the in-file one.

use std::error::Error;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, ListBuilder, StringBuilder, UInt32Builder,
    UInt64Builder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_parquet::{DictionaryPolicy, ParquetWriteOptions};
use empiroar_results::ArrowResultRecord;
use parquet::file::properties::WriterProperties;

pub const PARTITION_COLUMN: &str = "phenotype_id";

pub const CREDIBLE_SETS_TABLE: &str = "credible_sets";
pub const CS_VARIANTS_TABLE: &str = "cs_variants";
pub const VARIANT_ANCESTRY_TABLE: &str = "variant_ancestry";
pub const VARIANT_ANCESTRY_LBF_TABLE: &str = "variant_ancestry_lbf";

/// Logical schema (Hive partition column included) of one output table, by
/// its directory name.
pub fn logical_schema(table: &str) -> Option<Schema> {
    match table {
        CREDIBLE_SETS_TABLE => Some(credible_sets_logical_schema()),
        CS_VARIANTS_TABLE => Some(cs_variants_logical_schema()),
        VARIANT_ANCESTRY_TABLE => Some(variant_ancestry_logical_schema()),
        VARIANT_ANCESTRY_LBF_TABLE => Some(variant_ancestry_lbf_logical_schema()),
        _ => None,
    }
}

type BatchResult = Result<RecordBatch, Box<dyn Error + Send + Sync>>;

#[derive(Debug, Clone, PartialEq)]
pub struct CredibleSetRow {
    pub phenotype_id: Arc<str>,
    pub region_id: Arc<str>,
    /// 1-based, in the reference's `CS_ID` order within the region.
    pub cs_id: u32,
    pub cs_length: u32,
    pub purity: f64,
    pub max_pip_variant_id: Arc<str>,
    pub max_pip_position: u32,
    pub max_pip: f64,
    pub min_p_value: f64,
    /// Number of single effects `L` of the final fit.
    pub n_sig: u32,
    /// One entry per sample set, in run order; written as list columns.
    pub ancestries: Vec<CredibleSetAncestry>,
}

/// One sample set's view of a credible set.
#[derive(Debug, Clone, PartialEq)]
pub struct CredibleSetAncestry {
    pub sample_set_id: Arc<str>,
    /// `None` with one sample set or more than 64.
    pub posthoc_prob: Option<f64>,
    /// Smallest p-value among the set's members in this sample set (1 when no
    /// member has summary statistics here).
    pub min_p_value: f64,
    /// The lead (highest in-set PIP) member's GWAS row and LD-panel ALT
    /// frequency in this sample set; `None` where it has none.
    pub lead_beta: Option<f64>,
    pub lead_standard_error: Option<f64>,
    pub lead_p_value: Option<f64>,
    pub lead_aaf: Option<f64>,
}

/// One variant in one sample set: its GWAS row (ALT-referenced) and its
/// allele counts among the sample set's samples in the genotype dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct AncestryVariantStats {
    pub sample_set_id: Arc<str>,
    pub beta: Option<f64>,
    pub standard_error: Option<f64>,
    pub p_value: Option<f64>,
    /// The z fed to the model; `None` where the variant is not present here.
    pub z: Option<f64>,
    pub n_samples: Option<u32>,
    pub aaf: Option<f64>,
    pub maf: Option<f64>,
    pub mac: Option<u64>,
    pub in_ld_panel: bool,
    /// In the LD panel with a GWAS row: the variant contributes evidence here.
    pub present: bool,
}

fn ancestry_stats_fields() -> Vec<Field> {
    vec![
        str_field("sample_set_id"),
        f64_field("beta", true),
        f64_field("standard_error", true),
        f64_field("p_value", true),
        f64_field("z", true),
        Field::new("n_samples", DataType::UInt32, true),
        f64_field("aaf", true),
        f64_field("maf", true),
        Field::new("mac", DataType::UInt64, true),
        Field::new("in_ld_panel", DataType::Boolean, false),
        Field::new("present", DataType::Boolean, false),
    ]
}

fn ancestry_stats_column<R>(
    records: &[R],
    name: &str,
    stats: impl Fn(&R) -> &AncestryVariantStats,
) -> Option<ArrayRef> {
    Some(match name {
        "sample_set_id" => utf8(records, |r| &stats(r).sample_set_id),
        "beta" => f64s(records, |r| stats(r).beta),
        "standard_error" => f64s(records, |r| stats(r).standard_error),
        "p_value" => f64s(records, |r| stats(r).p_value),
        "z" => f64s(records, |r| stats(r).z),
        "n_samples" => opt_u32s(records, |r| stats(r).n_samples),
        "aaf" => f64s(records, |r| stats(r).aaf),
        "maf" => f64s(records, |r| stats(r).maf),
        "mac" => opt_u64s(records, |r| stats(r).mac),
        "in_ld_panel" => bools(records, |r| stats(r).in_ld_panel),
        "present" => bools(records, |r| stats(r).present),
        _ => return None,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct CsVariantRow {
    pub phenotype_id: Arc<str>,
    pub region_id: Arc<str>,
    pub cs_id: u32,
    pub variant_id: Arc<str>,
    pub chrom: Arc<str>,
    pub position: u32,
    pub ref_allele: Arc<str>,
    pub alt_allele: Arc<str>,
    pub cs_pip: f64,
    pub overall_pip: f64,
    /// This variant's log Bayes factor for this effect in this sample set.
    pub log_bf: f64,
    pub stats: AncestryVariantStats,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VariantAncestryRow {
    pub phenotype_id: Arc<str>,
    pub region_id: Arc<str>,
    pub variant_id: Arc<str>,
    pub chrom: Arc<str>,
    pub position: u32,
    pub ref_allele: Arc<str>,
    pub alt_allele: Arc<str>,
    pub overall_pip: f64,
    pub stats: AncestryVariantStats,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VariantAncestryLbfRow {
    pub phenotype_id: Arc<str>,
    pub region_id: Arc<str>,
    pub cs_id: u32,
    pub variant_id: Arc<str>,
    pub sample_set_id: Arc<str>,
    /// The effect's normalized `alpha` for this variant (`PIP(CS)`).
    pub cs_pip: f64,
    pub log_bf: f64,
}

fn utf8<R>(records: &[R], f: impl Fn(&R) -> &str) -> ArrayRef {
    let mut b = StringBuilder::new();
    for r in records {
        b.append_value(f(r));
    }
    Arc::new(b.finish())
}

fn u32s<R>(records: &[R], f: impl Fn(&R) -> u32) -> ArrayRef {
    let mut b = UInt32Builder::with_capacity(records.len());
    for r in records {
        b.append_value(f(r));
    }
    Arc::new(b.finish())
}

fn opt_u32s<R>(records: &[R], f: impl Fn(&R) -> Option<u32>) -> ArrayRef {
    let mut b = UInt32Builder::with_capacity(records.len());
    for r in records {
        b.append_option(f(r));
    }
    Arc::new(b.finish())
}

fn opt_u64s<R>(records: &[R], f: impl Fn(&R) -> Option<u64>) -> ArrayRef {
    let mut b = UInt64Builder::with_capacity(records.len());
    for r in records {
        b.append_option(f(r));
    }
    Arc::new(b.finish())
}

fn f64s<R>(records: &[R], f: impl Fn(&R) -> Option<f64>) -> ArrayRef {
    let mut b = Float64Builder::with_capacity(records.len());
    for r in records {
        b.append_option(f(r));
    }
    Arc::new(b.finish())
}

fn bools<R>(records: &[R], f: impl Fn(&R) -> bool) -> ArrayRef {
    let mut b = BooleanBuilder::with_capacity(records.len());
    for r in records {
        b.append_value(f(r));
    }
    Arc::new(b.finish())
}

/// The table's in-file schema: the logical fields minus the partition column.
fn physical(logical: Vec<Field>) -> Arc<Schema> {
    Arc::new(Schema::new(
        logical
            .into_iter()
            .filter(|f| f.name() != PARTITION_COLUMN)
            .collect::<Vec<_>>(),
    ))
}

fn build(schema: &Schema, table: &str, column: impl Fn(&str) -> Option<ArrayRef>) -> BatchResult {
    let columns = schema
        .fields()
        .iter()
        .map(|f| column(f.name()).ok_or_else(|| format!("{table}: unknown column '{}'", f.name())))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(RecordBatch::try_new(Arc::new(schema.clone()), columns)?)
}

fn writer_props(schema: &Schema) -> WriterProperties {
    ParquetWriteOptions::default()
        .with_dictionary(DictionaryPolicy::OnlyColumns(
            [
                "region_id",
                "sample_set_id",
                "chrom",
                "ref_allele",
                "alt_allele",
            ]
            .iter()
            .map(|c| c.to_string())
            .collect(),
        ))
        .build(schema)
}

fn str_field(name: &str) -> Field {
    Field::new(name, DataType::Utf8, false)
}

fn u32_field(name: &str) -> Field {
    Field::new(name, DataType::UInt32, false)
}

fn f64_field(name: &str, nullable: bool) -> Field {
    Field::new(name, DataType::Float64, nullable)
}

fn list_field(name: &str, item: Field) -> Field {
    Field::new(name, DataType::List(Arc::new(item)), false)
}

fn str_item() -> Field {
    Field::new("item", DataType::Utf8, false)
}

fn f64_item(nullable: bool) -> Field {
    Field::new("item", DataType::Float64, nullable)
}

fn ancestry_strs(records: &[CredibleSetRow], f: impl Fn(&CredibleSetAncestry) -> &str) -> ArrayRef {
    let mut b = ListBuilder::new(StringBuilder::new()).with_field(Arc::new(str_item()));
    for r in records {
        for a in &r.ancestries {
            b.values().append_value(f(a));
        }
        b.append(true);
    }
    Arc::new(b.finish())
}

fn ancestry_f64s(
    records: &[CredibleSetRow],
    nullable: bool,
    f: impl Fn(&CredibleSetAncestry) -> Option<f64>,
) -> ArrayRef {
    let mut b = ListBuilder::new(Float64Builder::new()).with_field(Arc::new(f64_item(nullable)));
    for r in records {
        for a in &r.ancestries {
            b.values().append_option(f(a));
        }
        b.append(true);
    }
    Arc::new(b.finish())
}

pub fn credible_sets_logical_schema() -> Schema {
    Schema::new(credible_sets_fields())
}

fn credible_sets_fields() -> Vec<Field> {
    vec![
        str_field(PARTITION_COLUMN),
        str_field("region_id"),
        u32_field("cs_id"),
        u32_field("cs_length"),
        f64_field("purity", false),
        str_field("max_pip_variant_id"),
        u32_field("max_pip_position"),
        f64_field("max_pip", false),
        f64_field("min_p_value", false),
        u32_field("n_sig"),
        list_field("sample_set_ids", str_item()),
        list_field("posthoc_prob", f64_item(true)),
        list_field("ancestry_min_p_value", f64_item(false)),
        list_field("lead_beta", f64_item(true)),
        list_field("lead_standard_error", f64_item(true)),
        list_field("lead_p_value", f64_item(true)),
        list_field("lead_aaf", f64_item(true)),
    ]
}

impl ArrowResultRecord for CredibleSetRow {
    fn schema() -> Arc<Schema> {
        physical(credible_sets_fields())
    }

    fn writer_props() -> WriterProperties {
        writer_props(&Self::schema())
    }

    fn populate_record_batch(records: &[Self], schema: &Schema) -> BatchResult {
        build(schema, CREDIBLE_SETS_TABLE, |name| {
            Some(match name {
                PARTITION_COLUMN => utf8(records, |r| &r.phenotype_id),
                "region_id" => utf8(records, |r| &r.region_id),
                "cs_id" => u32s(records, |r| r.cs_id),
                "cs_length" => u32s(records, |r| r.cs_length),
                "purity" => f64s(records, |r| Some(r.purity)),
                "max_pip_variant_id" => utf8(records, |r| &r.max_pip_variant_id),
                "max_pip_position" => u32s(records, |r| r.max_pip_position),
                "max_pip" => f64s(records, |r| Some(r.max_pip)),
                "min_p_value" => f64s(records, |r| Some(r.min_p_value)),
                "n_sig" => u32s(records, |r| r.n_sig),
                "sample_set_ids" => ancestry_strs(records, |a| &a.sample_set_id),
                "posthoc_prob" => ancestry_f64s(records, true, |a| a.posthoc_prob),
                "ancestry_min_p_value" => ancestry_f64s(records, false, |a| Some(a.min_p_value)),
                "lead_beta" => ancestry_f64s(records, true, |a| a.lead_beta),
                "lead_standard_error" => ancestry_f64s(records, true, |a| a.lead_standard_error),
                "lead_p_value" => ancestry_f64s(records, true, |a| a.lead_p_value),
                "lead_aaf" => ancestry_f64s(records, true, |a| a.lead_aaf),
                _ => return None,
            })
        })
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        (column == PARTITION_COLUMN).then_some(&*self.phenotype_id)
    }
}

pub fn cs_variants_logical_schema() -> Schema {
    Schema::new(cs_variants_fields())
}

fn cs_variants_fields() -> Vec<Field> {
    let mut fields = vec![
        str_field(PARTITION_COLUMN),
        str_field("region_id"),
        u32_field("cs_id"),
        str_field("variant_id"),
        str_field("chrom"),
        u32_field("position"),
        str_field("ref_allele"),
        str_field("alt_allele"),
        f64_field("cs_pip", false),
        f64_field("overall_pip", false),
    ];
    fields.extend(ancestry_stats_fields());
    fields.push(f64_field("log_bf", false));
    fields
}

impl ArrowResultRecord for CsVariantRow {
    fn schema() -> Arc<Schema> {
        physical(cs_variants_fields())
    }

    fn writer_props() -> WriterProperties {
        writer_props(&Self::schema())
    }

    fn populate_record_batch(records: &[Self], schema: &Schema) -> BatchResult {
        build(schema, CS_VARIANTS_TABLE, |name| {
            Some(match name {
                PARTITION_COLUMN => utf8(records, |r| &r.phenotype_id),
                "region_id" => utf8(records, |r| &r.region_id),
                "cs_id" => u32s(records, |r| r.cs_id),
                "variant_id" => utf8(records, |r| &r.variant_id),
                "chrom" => utf8(records, |r| &r.chrom),
                "position" => u32s(records, |r| r.position),
                "ref_allele" => utf8(records, |r| &r.ref_allele),
                "alt_allele" => utf8(records, |r| &r.alt_allele),
                "cs_pip" => f64s(records, |r| Some(r.cs_pip)),
                "overall_pip" => f64s(records, |r| Some(r.overall_pip)),
                "log_bf" => f64s(records, |r| Some(r.log_bf)),
                other => return ancestry_stats_column(records, other, |r| &r.stats),
            })
        })
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        (column == PARTITION_COLUMN).then_some(&*self.phenotype_id)
    }
}

pub fn variant_ancestry_logical_schema() -> Schema {
    Schema::new(variant_ancestry_fields())
}

fn variant_ancestry_fields() -> Vec<Field> {
    let mut fields = vec![
        str_field(PARTITION_COLUMN),
        str_field("region_id"),
        str_field("variant_id"),
        str_field("chrom"),
        u32_field("position"),
        str_field("ref_allele"),
        str_field("alt_allele"),
        f64_field("overall_pip", false),
    ];
    fields.extend(ancestry_stats_fields());
    fields
}

impl ArrowResultRecord for VariantAncestryRow {
    fn schema() -> Arc<Schema> {
        physical(variant_ancestry_fields())
    }

    fn writer_props() -> WriterProperties {
        writer_props(&Self::schema())
    }

    fn populate_record_batch(records: &[Self], schema: &Schema) -> BatchResult {
        build(schema, VARIANT_ANCESTRY_TABLE, |name| {
            Some(match name {
                PARTITION_COLUMN => utf8(records, |r| &r.phenotype_id),
                "region_id" => utf8(records, |r| &r.region_id),
                "variant_id" => utf8(records, |r| &r.variant_id),
                "chrom" => utf8(records, |r| &r.chrom),
                "position" => u32s(records, |r| r.position),
                "ref_allele" => utf8(records, |r| &r.ref_allele),
                "alt_allele" => utf8(records, |r| &r.alt_allele),
                "overall_pip" => f64s(records, |r| Some(r.overall_pip)),
                other => return ancestry_stats_column(records, other, |r| &r.stats),
            })
        })
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        (column == PARTITION_COLUMN).then_some(&*self.phenotype_id)
    }
}

pub fn variant_ancestry_lbf_logical_schema() -> Schema {
    Schema::new(variant_ancestry_lbf_fields())
}

fn variant_ancestry_lbf_fields() -> Vec<Field> {
    vec![
        str_field(PARTITION_COLUMN),
        str_field("region_id"),
        u32_field("cs_id"),
        str_field("variant_id"),
        str_field("sample_set_id"),
        f64_field("cs_pip", false),
        f64_field("log_bf", false),
    ]
}

impl ArrowResultRecord for VariantAncestryLbfRow {
    fn schema() -> Arc<Schema> {
        physical(variant_ancestry_lbf_fields())
    }

    fn writer_props() -> WriterProperties {
        writer_props(&Self::schema())
    }

    fn populate_record_batch(records: &[Self], schema: &Schema) -> BatchResult {
        build(schema, VARIANT_ANCESTRY_LBF_TABLE, |name| {
            Some(match name {
                PARTITION_COLUMN => utf8(records, |r| &r.phenotype_id),
                "region_id" => utf8(records, |r| &r.region_id),
                "cs_id" => u32s(records, |r| r.cs_id),
                "variant_id" => utf8(records, |r| &r.variant_id),
                "sample_set_id" => utf8(records, |r| &r.sample_set_id),
                "cs_pip" => f64s(records, |r| Some(r.cs_pip)),
                "log_bf" => f64s(records, |r| Some(r.log_bf)),
                _ => return None,
            })
        })
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        (column == PARTITION_COLUMN).then_some(&*self.phenotype_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_results::verify_schema_alignment;

    fn s(v: &str) -> Arc<str> {
        Arc::from(v)
    }

    #[test]
    fn credible_sets_batch_matches_its_declared_schema() {
        verify_schema_alignment(&[CredibleSetRow {
            phenotype_id: s("ldl"),
            region_id: s("1:100-200"),
            cs_id: 1,
            cs_length: 3,
            purity: 0.9,
            max_pip_variant_id: s("1:150:A:G"),
            max_pip_position: 150,
            max_pip: 0.8,
            min_p_value: 1e-12,
            n_sig: 5,
            ancestries: vec![
                CredibleSetAncestry {
                    sample_set_id: s("EUR"),
                    posthoc_prob: Some(0.99),
                    min_p_value: 1e-12,
                    lead_beta: Some(-0.12),
                    lead_standard_error: Some(0.02),
                    lead_p_value: Some(1e-12),
                    lead_aaf: Some(0.3),
                },
                CredibleSetAncestry {
                    sample_set_id: s("AFR"),
                    posthoc_prob: None,
                    min_p_value: 1.0,
                    lead_beta: None,
                    lead_standard_error: None,
                    lead_p_value: None,
                    lead_aaf: None,
                },
            ],
        }])
        .unwrap();
    }

    fn stats(sample_set_id: &str, present: bool) -> AncestryVariantStats {
        AncestryVariantStats {
            sample_set_id: s(sample_set_id),
            beta: Some(0.1),
            standard_error: Some(0.02),
            p_value: Some(5e-7),
            z: present.then_some(5.0),
            n_samples: Some(10_000),
            aaf: Some(0.7),
            maf: Some(0.3),
            mac: Some(6_000),
            in_ld_panel: present,
            present,
        }
    }

    #[test]
    fn cs_variants_batch_matches_its_declared_schema() {
        let row = CsVariantRow {
            phenotype_id: s("ldl"),
            region_id: s("1:100-200"),
            cs_id: 1,
            variant_id: s("1:150:A:G"),
            chrom: s("1"),
            position: 150,
            ref_allele: s("A"),
            alt_allele: s("G"),
            cs_pip: 0.8,
            overall_pip: 0.81,
            log_bf: 12.5,
            stats: stats("EUR", true),
        };
        let absent = CsVariantRow {
            stats: AncestryVariantStats {
                beta: None,
                standard_error: None,
                p_value: None,
                n_samples: None,
                ..stats("AFR", false)
            },
            ..row.clone()
        };
        verify_schema_alignment(&[row, absent]).unwrap();
    }

    #[test]
    fn variant_ancestry_batch_matches_its_declared_schema() {
        verify_schema_alignment(&[VariantAncestryRow {
            phenotype_id: s("ldl"),
            region_id: s("1:100-200"),
            variant_id: s("1:150:A:G"),
            chrom: s("1"),
            position: 150,
            ref_allele: s("A"),
            alt_allele: s("G"),
            overall_pip: 0.81,
            stats: stats("EUR", false),
        }])
        .unwrap();
    }

    #[test]
    fn variant_ancestry_lbf_batch_matches_its_declared_schema() {
        verify_schema_alignment(&[VariantAncestryLbfRow {
            phenotype_id: s("ldl"),
            region_id: s("1:100-200"),
            cs_id: 1,
            variant_id: s("1:150:A:G"),
            sample_set_id: s("AFR"),
            cs_pip: 0.8,
            log_bf: 12.5,
        }])
        .unwrap();
    }

    #[test]
    fn in_file_schemas_omit_only_the_partition_column() {
        for (logical, physical) in [
            (credible_sets_logical_schema(), CredibleSetRow::schema()),
            (cs_variants_logical_schema(), CsVariantRow::schema()),
            (
                variant_ancestry_logical_schema(),
                VariantAncestryRow::schema(),
            ),
            (
                variant_ancestry_lbf_logical_schema(),
                VariantAncestryLbfRow::schema(),
            ),
        ] {
            assert_eq!(physical.fields().len(), logical.fields().len() - 1);
            assert!(physical.field_with_name(PARTITION_COLUMN).is_err());
        }
    }
}
