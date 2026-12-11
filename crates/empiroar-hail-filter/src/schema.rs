use arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, StringBuilder, UInt32Builder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use serde_json::{json, Value};
use std::sync::Arc;

use crate::decode::DecodedRow;
use crate::error::HailError;

/// Rows per scan batch. A cap, not a target.
pub const SCAN_BATCH_ROWS: usize = 65_536;

/// GWAS physical columns whose types already match the Hail row. Order is the
/// GWAS physical order. `beta`, `standard_error`, and `aaf` are Float32 there
/// and are not reused.
const GWAS_MATCHED: &[&str] = &[
    "genetic_entity_id",
    "position",
    "effect_allele",
    "other_allele",
    "p_value",
    "n_alt_alleles",
];

/// Hail Float64 statistics appended after the matched GWAS columns. Not the
/// GWAS Float32 `beta` / `standard_error` / `aaf` fields.
const HAIL_FLOAT64: &[(&str, &str)] = &[("BETA", "beta"), ("SE", "se"), ("AF_Allele2", "af")];

/// Columns the compare command reads. `n_cases`, `n_controls`, and `n` are
/// copied from the table globals onto every row. Ancestry leaves `het_q`,
/// `ac_case`, and `ac_ctrl` null. META writes `Het_Q` and the case/control
/// allele counts, which are `Float64` in that etype. `ln_p` stays null:
/// neither etype carries it.
const COMPARE_FIELDS: &[(&str, DataType)] = &[
    ("pvalue_log10", DataType::Float64),
    ("is_spa", DataType::Boolean),
    ("af_case", DataType::Float64),
    ("af_ctrl", DataType::Float64),
    ("missing_rate", DataType::Float64),
    ("n_cases", DataType::Int32),
    ("n_controls", DataType::Int32),
    ("n", DataType::Int32),
    ("mac", DataType::UInt32),
    ("passes_mac", DataType::Boolean),
    ("het_q", DataType::Float64),
    ("ac_case", DataType::Float64),
    ("ac_ctrl", DataType::Float64),
    ("ln_p", DataType::Float64),
    ("tstat", DataType::Float64),
    ("var", DataType::Float64),
];

/// In-file schema: matched GWAS physical columns, Hail Float64 `beta` / `se` /
/// `af`, then the compare columns. Existing columns stay. The union is legal
/// for a glob that mixes ancestry and META tables.
pub fn mapped_physical_schema() -> Schema {
    let physical = empiroar_gwas::results_repo::gwas_physical_schema();
    let mut fields = physical
        .fields()
        .iter()
        .filter(|field| GWAS_MATCHED.contains(&field.name().as_str()))
        .map(|field| field.as_ref().clone())
        .collect::<Vec<Field>>();
    for (_, name) in HAIL_FLOAT64 {
        fields.push(Field::new(*name, DataType::Float64, true));
    }
    for (name, dtype) in COMPARE_FIELDS {
        let nullable = *name != "passes_mac";
        fields.push(Field::new(*name, dtype.clone(), nullable));
    }
    Schema::new(fields)
}

/// `min(AC, 2N - AC)`. Null when `n` or AC is missing, or when `2N - AC` is negative.
pub fn mac_of(ac: Option<i64>, n: Option<i32>) -> Option<u32> {
    let ac = ac?;
    let n = n?;
    if ac < 0 || n < 0 {
        return None;
    }
    let complement = 2i64 * i64::from(n) - ac;
    if complement < 0 {
        return None;
    }
    let mac = ac.min(complement);
    u32::try_from(mac).ok()
}

/// `mac >= mac_min`. A null mac does not pass.
pub fn passes_mac(mac: Option<u32>, mac_min: u32) -> bool {
    mac.is_some_and(|value| value >= mac_min)
}

pub fn column_map_json() -> Value {
    json!([
        {"hail": "CHR+POS+alleles", "arrow": "genetic_entity_id"},
        {"hail": "POS", "arrow": "position"},
        {"hail": "alleles[1]", "arrow": "effect_allele"},
        {"hail": "alleles[0]", "arrow": "other_allele"},
        {"hail": "Pvalue", "arrow": "p_value"},
        {"hail": "AC_Allele2", "arrow": "n_alt_alleles"},
        {
            "hail": "BETA",
            "arrow": "beta",
            "nullable": true,
            "note": "Float64, not GWAS Float32 standard_error/beta; null when Hail BETA is missing"
        },
        {
            "hail": "SE",
            "arrow": "se",
            "nullable": true,
            "note": "Float64, not GWAS Float32 standard_error; null when Hail SE is missing"
        },
        {
            "hail": "AF_Allele2",
            "arrow": "af",
            "nullable": true,
            "note": "Float64, not GWAS Float32 aaf; null when Hail AF_Allele2 is missing"
        }
    ])
}

/// Write `rows` with no globals. `n`, `mac`, and `passes_mac` are null / false.
/// The scan path uses [`rows_to_batch_with`].
pub fn rows_to_batch(rows: &[DecodedRow]) -> Result<RecordBatch, HailError> {
    rows_to_batch_with(rows, &[], DEFAULT_MAC_MIN)
}

/// Default `--mac-min`. A written row with `mac >=` this bound has `passes_mac`.
pub const DEFAULT_MAC_MIN: u32 = 20;

/// Default `--hit-thresholds`, in the order the funnel records them.
pub const DEFAULT_HIT_THRESHOLDS: &str = "0.05,1e-3,1e-5,5e-8";

/// Write `rows`, copying `globals` (one per row, same order) onto `n_cases`,
/// `n_controls`, and `n`. `mac_min` is the `passes_mac` bound (`mac >= mac_min`).
pub fn rows_to_batch_with(
    rows: &[DecodedRow],
    globals: &[crate::decode::HailGlobals],
    mac_min: u32,
) -> Result<RecordBatch, HailError> {
    for row in rows {
        require_key(row)?;
    }
    let schema = mapped_physical_schema();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        columns.push(build_column(
            field.name(),
            field.data_type(),
            rows,
            globals,
            mac_min,
        )?);
    }
    RecordBatch::try_new(Arc::new(schema), columns).map_err(HailError::from)
}

fn require_key(row: &DecodedRow) -> Result<(), HailError> {
    if row.chr.is_none() {
        return Err(HailError::MissingField { field: "CHR" });
    }
    if row.pos.is_none() {
        return Err(HailError::MissingField { field: "POS" });
    }
    Ok(())
}

fn build_column(
    name: &str,
    dtype: &DataType,
    rows: &[DecodedRow],
    globals: &[crate::decode::HailGlobals],
    mac_min: u32,
) -> Result<ArrayRef, HailError> {
    match name {
        "genetic_entity_id" => {
            let mut b = StringBuilder::new();
            for row in rows {
                b.append_value(genetic_entity_id(row));
            }
            Ok(Arc::new(b.finish()))
        }
        "position" => match dtype {
            DataType::UInt32 => {
                let mut b = UInt32Builder::new();
                for row in rows {
                    let pos = row.pos.ok_or(HailError::MissingField { field: "POS" })?;
                    let pos = u32::try_from(pos)
                        .map_err(|_| HailError::Arrow(format!("negative position {pos}")))?;
                    b.append_value(pos);
                }
                Ok(Arc::new(b.finish()))
            }
            other => Err(HailError::Arrow(format!("position type {other:?}"))),
        },
        "effect_allele" => utf8(rows, |row| row.alt_allele.as_str()),
        "other_allele" => utf8(rows, |row| row.ref_allele.as_str()),
        "p_value" => {
            let mut b = Float64Builder::new();
            for row in rows {
                match row.pvalue {
                    Some(value) if value.is_finite() => b.append_value(value),
                    _ => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        "n_alt_alleles" => match dtype {
            DataType::UInt32 => {
                let mut b = UInt32Builder::new();
                for row in rows {
                    let ac = row.ac.ok_or(HailError::MissingField {
                        field: "AC_Allele2",
                    })?;
                    let ac = u32::try_from(ac).map_err(|_| {
                        HailError::Arrow(format!("AC {ac} does not fit n_alt_alleles"))
                    })?;
                    b.append_value(ac);
                }
                Ok(Arc::new(b.finish()))
            }
            other => Err(HailError::Arrow(format!("n_alt_alleles type {other:?}"))),
        },
        "beta" => optional_f64(rows, |row| row.beta),
        "se" => optional_f64(rows, |row| row.se),
        "af" => optional_f64(rows, |row| row.af),
        "pvalue_log10" => optional_f64(rows, |row| row.pvalue_log10),
        "is_spa" => optional_bool(rows, |row| row.is_spa),
        "af_case" => optional_f64(rows, |row| row.af_case),
        "af_ctrl" => optional_f64(rows, |row| row.af_ctrl),
        "missing_rate" => optional_f64(rows, |row| row.missing_rate),
        "n_cases" => global_i32(rows, globals, |g| g.n_cases),
        "n_controls" => global_i32(rows, globals, |g| g.n_controls),
        "n" => global_i32(rows, globals, |g| g.n),
        "mac" => {
            let mut b = UInt32Builder::new();
            for (index, row) in rows.iter().enumerate() {
                let n = globals.get(index).and_then(|g| g.n);
                match mac_of(row.ac, n) {
                    Some(value) => b.append_value(value),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        "passes_mac" => {
            let mut b = BooleanBuilder::new();
            for (index, row) in rows.iter().enumerate() {
                let n = globals.get(index).and_then(|g| g.n);
                b.append_value(passes_mac(mac_of(row.ac, n), mac_min));
            }
            Ok(Arc::new(b.finish()))
        }
        "het_q" => optional_f64(rows, |row| row.het_q),
        "ac_case" => optional_f64(rows, |row| row.ac_case),
        "ac_ctrl" => optional_f64(rows, |row| row.ac_ctrl),
        // Neither pinned etype carries a natural-log p. Leave it null.
        "ln_p" => null_column(dtype, rows.len()),
        "tstat" => optional_f64(rows, |row| row.tstat),
        "var" => optional_f64(rows, |row| row.var),
        other => Err(HailError::Arrow(format!("unmapped column {other}"))),
    }
}

fn null_column(dtype: &DataType, len: usize) -> Result<ArrayRef, HailError> {
    match dtype {
        DataType::Float64 => {
            let mut b = Float64Builder::new();
            for _ in 0..len {
                b.append_null();
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Int32 => {
            let mut b = Int32Builder::new();
            for _ in 0..len {
                b.append_null();
            }
            Ok(Arc::new(b.finish()))
        }
        other => Err(HailError::Arrow(format!("null column type {other:?}"))),
    }
}

fn optional_bool(
    rows: &[DecodedRow],
    pick: impl Fn(&DecodedRow) -> Option<bool>,
) -> Result<ArrayRef, HailError> {
    let mut b = BooleanBuilder::new();
    for row in rows {
        match pick(row) {
            Some(value) => b.append_value(value),
            None => b.append_null(),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn global_i32(
    rows: &[DecodedRow],
    globals: &[crate::decode::HailGlobals],
    pick: impl Fn(&crate::decode::HailGlobals) -> Option<i32>,
) -> Result<ArrayRef, HailError> {
    let mut b = Int32Builder::new();
    for index in 0..rows.len() {
        match globals.get(index).and_then(&pick) {
            Some(value) => b.append_value(value),
            None => b.append_null(),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn optional_f64(
    rows: &[DecodedRow],
    pick: impl Fn(&DecodedRow) -> Option<f64>,
) -> Result<ArrayRef, HailError> {
    let mut b = Float64Builder::new();
    for row in rows {
        match pick(row) {
            Some(value) => b.append_value(value),
            None => b.append_null(),
        }
    }
    Ok(Arc::new(b.finish()))
}

fn utf8(rows: &[DecodedRow], pick: impl Fn(&DecodedRow) -> &str) -> Result<ArrayRef, HailError> {
    let mut b = StringBuilder::new();
    for row in rows {
        b.append_value(pick(row));
    }
    Ok(Arc::new(b.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{DecodedRow, HailGlobals};
    use arrow::array::Array;

    fn row_with_ac(ac: Option<i64>) -> DecodedRow {
        DecodedRow {
            contig: Some("chr1".into()),
            position: Some(100),
            ref_allele: "A".into(),
            alt_allele: "G".into(),
            phenoname: "1".into(),
            chr: Some("chr1".into()),
            pos: Some(100),
            marker_id: None,
            ac,
            af: None,
            missing_rate: None,
            beta: Some(0.1),
            se: Some(0.2),
            tstat: None,
            var: None,
            pvalue: Some(0.01),
            pvalue_log10: Some(2.0),
            pvalue_na: None,
            is_spa: None,
            af_case: None,
            af_ctrl: None,
            het_q: None,
            ac_case: None,
            ac_ctrl: None,
            pvalue_log: None,
        }
    }

    fn globals_with_n(n: i32) -> HailGlobals {
        HailGlobals {
            heritability: None,
            saige_version: String::new(),
            inv_normalized: String::new(),
            n_cases: Some(0),
            n_controls: Some(0),
            n: Some(n),
            phenoname: Some("1".into()),
        }
    }

    #[test]
    fn mac_of_rejects_a_negative_count_and_an_impossible_complement() {
        assert_eq!(mac_of(Some(-1), Some(10)), None);
        assert_eq!(mac_of(Some(21), Some(10)), None);
        assert_eq!(mac_of(Some(4), None), None);
    }

    #[test]
    fn n_alt_alleles_keeps_u32_max_and_refuses_the_next_count() {
        // `n_alt_alleles` is the raw count when it fits `u32`. `mac` is an
        // independent null when `2N < AC`. i32::MAX is the largest globals N.
        let fits = rows_to_batch_with(
            &[row_with_ac(Some(i32::MAX as i64))],
            &[globals_with_n(i32::MAX)],
            DEFAULT_MAC_MIN,
        )
        .expect("i32::MAX fits u32");
        let ac = fits
            .column_by_name("n_alt_alleles")
            .expect("column")
            .as_any()
            .downcast_ref::<arrow::array::UInt32Array>()
            .expect("u32");
        assert_eq!(ac.value(0), i32::MAX as u32);

        let overflow = u32::MAX as i64 + 1;
        let err = rows_to_batch_with(&[row_with_ac(Some(overflow))], &[], DEFAULT_MAC_MIN)
            .expect_err("AC past u32");
        let message = err.to_string();
        assert!(
            message.contains(&overflow.to_string()),
            "error should name the AC, got {message}"
        );
        assert!(message.contains("n_alt_alleles"), "{message}");
    }

    #[test]
    fn one_unfit_ac_fails_the_batch_and_writes_no_rows() {
        let good = row_with_ac(Some(4));
        let wide = row_with_ac(Some(1_i64 << 32));
        let negative = row_with_ac(Some(-1));
        for (label, bad) in [("wide", wide), ("negative", negative)] {
            let err =
                rows_to_batch_with(&[good.clone(), bad], &[], DEFAULT_MAC_MIN).expect_err(label);
            let message = err.to_string();
            assert!(message.contains("n_alt_alleles"), "{label}: {message}");
        }
    }

    #[test]
    fn missing_pooled_n_writes_null_mac_and_does_not_pass() {
        let row = row_with_ac(Some(4));
        let mut globals = globals_with_n(100);
        globals.n = None;
        let batch = rows_to_batch_with(&[row], &[globals], DEFAULT_MAC_MIN).expect("batch");
        let n = batch
            .column_by_name("n")
            .expect("n")
            .as_any()
            .downcast_ref::<arrow::array::Int32Array>()
            .expect("i32");
        let mac = batch
            .column_by_name("mac")
            .expect("mac")
            .as_any()
            .downcast_ref::<arrow::array::UInt32Array>()
            .expect("u32");
        let passes = batch
            .column_by_name("passes_mac")
            .expect("passes_mac")
            .as_any()
            .downcast_ref::<arrow::array::BooleanArray>()
            .expect("bool");
        assert!(n.is_null(0));
        assert!(mac.is_null(0));
        assert!(!passes.value(0));
    }
}

/// The `genetic_entity_id` string this row will be written as.
pub(crate) fn genetic_entity_id(row: &DecodedRow) -> String {
    let chr = row.chr.as_deref().unwrap_or("");
    let chrom = chr.strip_prefix("chr").unwrap_or(chr);
    let pos = row.pos.unwrap_or(0);
    format!("{chrom}:{pos}:{}:{}", row.ref_allele, row.alt_allele)
}
