//! Per-variant `info` struct column: optional embedded QC (skeleton) and helpers.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Float64Array, StructArray, UInt32Array, UInt32Builder};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{DataType, Field, Fields};
use arrow::record_batch::RecordBatch;

/// Scalar ALT-centric QC fields stored under `info.variant_qc` when populated.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddedVariantQc {
    pub n_het: u32,
    pub n_hom_alt: u32,
    pub n_hom_ref: u32,
    pub n_missing: u32,
    pub n_not_missing: u32,
    pub ac: u32,
    pub maf: f64,
    pub mac: u32,
    pub hwe_pvalue: Option<f64>,
}

/// Per-variant extension metadata persisted in the `info` parquet struct.
#[derive(Debug, Clone, PartialEq)]
pub struct RoarVariantInfo {
    pub variant_qc: Option<EmbeddedVariantQc>,
    /// Set on reference-fallback rows (`Mismatch` / `Ambiguous`).
    pub reference_alignment: Option<String>,
}

impl Default for RoarVariantInfo {
    fn default() -> Self {
        Self::empty()
    }
}

impl RoarVariantInfo {
    pub fn empty() -> Self {
        Self {
            variant_qc: None,
            reference_alignment: None,
        }
    }
}

/// Leaf fields for `info.variant_qc`.
pub fn embedded_variant_qc_fields() -> Fields {
    Fields::from(vec![
        Field::new("n_het", DataType::UInt32, true),
        Field::new("n_hom_alt", DataType::UInt32, true),
        Field::new("n_hom_ref", DataType::UInt32, true),
        Field::new("n_missing", DataType::UInt32, true),
        Field::new("n_not_missing", DataType::UInt32, true),
        Field::new("ac", DataType::UInt32, true),
        Field::new("maf", DataType::Float64, true),
        Field::new("mac", DataType::UInt32, true),
        Field::new("hwe_pvalue", DataType::Float64, true),
    ])
}

/// Arrow struct field for the top-level `info` column.
pub fn info_struct_field() -> Field {
    Field::new_struct(
        "info",
        Fields::from(vec![
            Field::new_struct("variant_qc", embedded_variant_qc_fields(), true),
            Field::new("reference_alignment", DataType::Utf8, true),
        ]),
        false,
    )
}

fn read_u32_field(array: &StructArray, name: &str, row: usize) -> Option<u32> {
    let col = array.column_by_name(name)?;
    col.as_any()
        .downcast_ref::<UInt32Array>()
        .filter(|a| a.is_valid(row))
        .map(|a| a.value(row))
}

fn read_f64_field(array: &StructArray, name: &str, row: usize) -> Option<f64> {
    let col = array.column_by_name(name)?;
    col.as_any()
        .downcast_ref::<Float64Array>()
        .filter(|a| a.is_valid(row))
        .map(|a| a.value(row))
}

fn decode_embedded_variant_qc(array: &StructArray, row: usize) -> Option<EmbeddedVariantQc> {
    if !array.is_valid(row) {
        return None;
    }
    Some(EmbeddedVariantQc {
        n_het: read_u32_field(array, "n_het", row)?,
        n_hom_alt: read_u32_field(array, "n_hom_alt", row)?,
        n_hom_ref: read_u32_field(array, "n_hom_ref", row)?,
        n_missing: read_u32_field(array, "n_missing", row)?,
        n_not_missing: read_u32_field(array, "n_not_missing", row)?,
        ac: read_u32_field(array, "ac", row)?,
        maf: read_f64_field(array, "maf", row)?,
        mac: read_u32_field(array, "mac", row)?,
        hwe_pvalue: read_f64_field(array, "hwe_pvalue", row),
    })
}

/// Read `RoarVariantInfo` from an `info` struct column at `row`.
pub fn read_info_from_batch(batch: &RecordBatch, row: usize) -> RoarVariantInfo {
    let Some(info_col) = batch.column_by_name("info") else {
        return RoarVariantInfo::empty();
    };
    let Some(info_array) = info_col.as_any().downcast_ref::<StructArray>() else {
        return RoarVariantInfo::empty();
    };
    if !info_array.is_valid(row) {
        return RoarVariantInfo::empty();
    }

    let reference_alignment = read_reference_alignment(info_array, row);

    let Some(qc_col) = info_array.column_by_name("variant_qc") else {
        return RoarVariantInfo {
            variant_qc: None,
            reference_alignment,
        };
    };
    let Some(qc_struct) = qc_col.as_any().downcast_ref::<StructArray>() else {
        return RoarVariantInfo {
            variant_qc: None,
            reference_alignment,
        };
    };

    RoarVariantInfo {
        variant_qc: decode_embedded_variant_qc(qc_struct, row),
        reference_alignment,
    }
}

fn read_reference_alignment(info_array: &StructArray, row: usize) -> Option<String> {
    let col = info_array.column_by_name("reference_alignment")?;
    col.as_any()
        .downcast_ref::<arrow::array::StringArray>()
        .filter(|a| a.is_valid(row))
        .map(|a| a.value(row).to_string())
}

fn append_null_u32(n: usize) -> ArrayRef {
    Arc::new(UInt32Array::new_null(n))
}

fn append_null_f64(n: usize) -> ArrayRef {
    Arc::new(Float64Array::new_null(n))
}

fn build_null_variant_qc_array(num_rows: usize) -> ArrayRef {
    let fields = embedded_variant_qc_fields();
    let columns = vec![
        append_null_u32(num_rows),
        append_null_u32(num_rows),
        append_null_u32(num_rows),
        append_null_u32(num_rows),
        append_null_u32(num_rows),
        append_null_u32(num_rows),
        append_null_f64(num_rows),
        append_null_u32(num_rows),
        append_null_f64(num_rows),
    ];
    Arc::new(StructArray::new(
        fields,
        columns,
        Some(NullBuffer::new_null(num_rows)),
    ))
}

/// Build the `info` struct column for `num_rows` rows (variant_qc always null in this phase).
pub fn build_info_array(infos: &[RoarVariantInfo]) -> ArrayRef {
    let num_rows = infos.len();

    let variant_qc_arrays: Vec<ArrayRef> = if infos.iter().any(|i| i.variant_qc.is_some()) {
        build_populated_variant_qc_columns(infos)
    } else {
        vec![build_null_variant_qc_array(num_rows)]
    };

    let reference_alignment = build_reference_alignment_array(infos);

    let info_fields = Fields::from(vec![
        Field::new_struct("variant_qc", embedded_variant_qc_fields(), true),
        Field::new("reference_alignment", DataType::Utf8, true),
    ]);

    let mut columns = variant_qc_arrays;
    columns.push(reference_alignment);

    Arc::new(StructArray::new(info_fields, columns, None))
}

fn build_reference_alignment_array(infos: &[RoarVariantInfo]) -> ArrayRef {
    let mut builder = arrow::array::StringBuilder::with_capacity(infos.len(), infos.len() * 8);
    for info in infos {
        match &info.reference_alignment {
            Some(value) => builder.append_value(value),
            None => builder.append_null(),
        }
    }
    Arc::new(builder.finish())
}

fn build_populated_variant_qc_columns(infos: &[RoarVariantInfo]) -> Vec<ArrayRef> {
    let num_rows = infos.len();
    let mut n_het = UInt32Builder::with_capacity(num_rows);
    let mut n_hom_alt = UInt32Builder::with_capacity(num_rows);
    let mut n_hom_ref = UInt32Builder::with_capacity(num_rows);
    let mut n_missing = UInt32Builder::with_capacity(num_rows);
    let mut n_not_missing = UInt32Builder::with_capacity(num_rows);
    let mut ac = UInt32Builder::with_capacity(num_rows);
    let mut maf = arrow::array::Float64Builder::with_capacity(num_rows);
    let mut mac = UInt32Builder::with_capacity(num_rows);
    let mut hwe = arrow::array::Float64Builder::with_capacity(num_rows);
    let mut qc_present = arrow::array::BooleanBuilder::with_capacity(num_rows);

    for info in infos {
        if let Some(qc) = &info.variant_qc {
            qc_present.append_value(true);
            n_het.append_value(qc.n_het);
            n_hom_alt.append_value(qc.n_hom_alt);
            n_hom_ref.append_value(qc.n_hom_ref);
            n_missing.append_value(qc.n_missing);
            n_not_missing.append_value(qc.n_not_missing);
            ac.append_value(qc.ac);
            maf.append_value(qc.maf);
            mac.append_value(qc.mac);
            match qc.hwe_pvalue {
                Some(v) => hwe.append_value(v),
                None => hwe.append_null(),
            }
        } else {
            qc_present.append_value(false);
            n_het.append_null();
            n_hom_alt.append_null();
            n_hom_ref.append_null();
            n_missing.append_null();
            n_not_missing.append_null();
            ac.append_null();
            maf.append_null();
            mac.append_null();
            hwe.append_null();
        }
    }

    let present = qc_present.finish();
    let null_buffer = NullBuffer::from(
        (0..num_rows)
            .map(|row| present.is_valid(row) && present.value(row))
            .collect::<Vec<_>>(),
    );

    let columns = vec![
        Arc::new(n_het.finish()) as ArrayRef,
        Arc::new(n_hom_alt.finish()),
        Arc::new(n_hom_ref.finish()),
        Arc::new(n_missing.finish()),
        Arc::new(n_not_missing.finish()),
        Arc::new(ac.finish()),
        Arc::new(maf.finish()),
        Arc::new(mac.finish()),
        Arc::new(hwe.finish()),
    ];

    vec![Arc::new(StructArray::new(
        embedded_variant_qc_fields(),
        columns,
        Some(null_buffer),
    ))]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn build_and_read_null_info_round_trips() {
        let infos = vec![RoarVariantInfo::empty(); 3];
        let info_array = build_info_array(&infos);
        let batch = RecordBatch::try_new(
            Arc::new(arrow::datatypes::Schema::new(vec![info_struct_field()])),
            vec![info_array],
        )
        .expect("batch");

        for row in 0..3 {
            let parsed = read_info_from_batch(&batch, row);
            assert_eq!(parsed, RoarVariantInfo::empty());
        }
    }

    #[test]
    fn populated_variant_qc_round_trips() {
        let infos = vec![RoarVariantInfo {
            variant_qc: Some(EmbeddedVariantQc {
                n_het: 1,
                n_hom_alt: 2,
                n_hom_ref: 3,
                n_missing: 0,
                n_not_missing: 6,
                ac: 5,
                maf: 0.42,
                mac: 5,
                hwe_pvalue: Some(0.01),
            }),
            reference_alignment: None,
        }];
        let info_array = build_info_array(&infos);
        let batch = RecordBatch::try_new(
            Arc::new(arrow::datatypes::Schema::new(vec![info_struct_field()])),
            vec![info_array],
        )
        .expect("batch");

        let parsed = read_info_from_batch(&batch, 0);
        assert_eq!(parsed.variant_qc, infos[0].variant_qc);
    }
}
