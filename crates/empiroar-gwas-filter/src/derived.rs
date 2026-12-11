//! Columns appended to a filtered batch. Not analysis-time statistics.
//!
//! `mac` is `min` of the allele counts already on the row. `passes_mac` and
//! `passes_mcc` are flags; they do not drop rows. The p-threshold remains the
//! only retention bound.

use std::sync::Arc;

use arrow::array::{Array, BooleanArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::error::FilterError;

pub const MAC_COLUMN: &str = "mac";
pub const PASSES_MAC_COLUMN: &str = "passes_mac";
pub const PASSES_MCC_COLUMN: &str = "passes_mcc";

const GWAS_P: &str = "p_value";
const META_P: &str = "meta_p_value";
const GWAS_ALT: &str = "n_alt_alleles";
const GWAS_REF: &str = "n_ref_alleles";
const META_ALT: &str = "n_alt_alleles_total";
const META_REF: &str = "n_ref_alleles_total";
const GWAS_MCC: &str = "min_cell_count";

/// Which headline and count columns the input tree uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultKind {
    /// GWAS: `p_value`, allele counts, `min_cell_count`, optional `error_kind`.
    Gwas,
    /// Meta: `meta_p_value` and allele totals. `passes_mcc` is always false.
    Meta,
}

impl ResultKind {
    /// A tree is one or the other. `meta_p_value` wins when both are present.
    pub fn detect(schema: &Schema) -> Result<Self, FilterError> {
        if schema.field_with_name(META_P).is_ok() {
            return Ok(Self::Meta);
        }
        if schema.field_with_name(GWAS_P).is_ok() {
            return Ok(Self::Gwas);
        }
        Err(FilterError::Io {
            message: "input schema has neither p_value nor meta_p_value".into(),
        })
    }

    fn alt_column(self) -> &'static str {
        match self {
            Self::Gwas => GWAS_ALT,
            Self::Meta => META_ALT,
        }
    }

    fn ref_column(self) -> &'static str {
        match self {
            Self::Gwas => GWAS_REF,
            Self::Meta => META_REF,
        }
    }
}

/// Bounds copied onto every written row. Not a retention filter.
#[derive(Debug, Clone, Copy)]
pub struct DerivedBounds {
    pub mac_min: u32,
    pub mcc_min: u32,
}

/// `physical` plus `mac`, `passes_mac`, and `passes_mcc`.
///
/// Existing columns stay in their original order. The three derived columns
/// are appended.
pub fn append_derived(physical: &Schema) -> Arc<Schema> {
    let mut fields: Vec<Arc<Field>> = physical.fields().iter().cloned().collect();
    fields.push(Arc::new(Field::new(MAC_COLUMN, DataType::UInt32, true)));
    fields.push(Arc::new(Field::new(
        PASSES_MAC_COLUMN,
        DataType::Boolean,
        false,
    )));
    fields.push(Arc::new(Field::new(
        PASSES_MCC_COLUMN,
        DataType::Boolean,
        false,
    )));
    Arc::new(Schema::new(fields))
}

/// Append derived columns to a batch that already matches `input_physical`.
pub fn append_columns(
    batch: &RecordBatch,
    bounds: DerivedBounds,
) -> Result<RecordBatch, FilterError> {
    let kind = ResultKind::detect(batch.schema().as_ref())?;
    let mac = mac_column(batch, kind)?;
    let passes_mac = passes_mac(&mac, bounds.mac_min);
    let passes_mcc = passes_mcc(batch, kind, bounds.mcc_min)?;
    let schema = append_derived(batch.schema().as_ref());
    let mut columns = batch.columns().to_vec();
    columns.push(Arc::new(mac));
    columns.push(Arc::new(passes_mac));
    columns.push(Arc::new(passes_mcc));
    RecordBatch::try_new(schema, columns).map_err(|error| FilterError::Io {
        message: format!("append derived columns: {error}"),
    })
}

fn mac_column(batch: &RecordBatch, kind: ResultKind) -> Result<UInt32Array, FilterError> {
    let alt = uint32_column(batch, kind.alt_column())?;
    let reference = uint32_column(batch, kind.ref_column())?;
    let mut values = Vec::with_capacity(batch.num_rows());
    for index in 0..batch.num_rows() {
        let mac = match (alt.is_valid(index), reference.is_valid(index)) {
            (true, true) => Some(alt.value(index).min(reference.value(index))),
            _ => None,
        };
        values.push(mac);
    }
    Ok(UInt32Array::from(values))
}

/// `mac >= mac_min`. A null `mac` is false.
fn passes_mac(mac: &UInt32Array, mac_min: u32) -> BooleanArray {
    let flags: Vec<bool> = (0..mac.len())
        .map(|index| mac.is_valid(index) && mac.value(index) >= mac_min)
        .collect();
    BooleanArray::from(flags)
}

/// GWAS: `min_cell_count > mcc_min`. A null cell count is false.
///
/// Meta does not consult `meta_mcc`. Every meta row is false: the cell-count
/// cut is an ancestry-row rule, and pooled MAC is the meta rule.
fn passes_mcc(
    batch: &RecordBatch,
    kind: ResultKind,
    mcc_min: u32,
) -> Result<BooleanArray, FilterError> {
    let flags = match kind {
        ResultKind::Meta => vec![false; batch.num_rows()],
        ResultKind::Gwas => {
            let cells = uint32_column(batch, GWAS_MCC)?;
            (0..batch.num_rows())
                .map(|index| cells.is_valid(index) && cells.value(index) > mcc_min)
                .collect()
        }
    };
    Ok(BooleanArray::from(flags))
}

fn uint32_column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a UInt32Array, FilterError> {
    let array = batch.column_by_name(name).ok_or_else(|| FilterError::Io {
        message: format!("input batch is missing column {name}"),
    })?;
    array
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| FilterError::Io {
            message: format!("{name} must be UInt32, got {}", array.data_type()),
        })
}
