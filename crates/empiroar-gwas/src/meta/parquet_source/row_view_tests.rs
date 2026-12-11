//! RecordBatch fixtures for the projected-row view tests.
//!
//! These builders exist only so the view tests can lock column widths and
//! headline absence without living in the view module itself.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Float32Array, Float64Array, StringArray, UInt32Array};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;

use super::{parse_regression_type, MetaArrowBatch, MetaColumnPlan};
use crate::entities::RegressionType;
use crate::meta::input_row::MetaInputRow;

#[test]
fn parse_regression_type_maps_spa() {
    // Regression test: the GWAS writer emits "SPA" (RegressionType::label),
    // and replay must map it back to SPA rather than silently to None,
    // which would diverge from the inline path's regression_types column.
    assert_eq!(parse_regression_type("SPA"), (RegressionType::SPA, false));
}

/// Build a `RecordBatch` carrying exactly the projected meta columns.
/// `count_dt` selects the Arrow width for the count columns so the test
/// can exercise both the canonical UInt32 and the legacy Int64 path
/// through `CountView`.
fn projected_batch(count_dt: DataType) -> RecordBatch {
    use arrow::array::{Float32Array, Float64Array, Int64Array, UInt32Array};
    use arrow::datatypes::{Field, Schema};

    // Two rows: [0] Fisher-exact with a null SE and populated 2x2 cells,
    // [1] a score row with a present SE.
    let variant_id = StringArray::from(vec!["chr1:100:A:G", "chr1:200:C:T"]);
    let position = UInt32Array::from(vec![100u32, 200u32]);
    let p_value = Float64Array::from(vec![Some(0.01_f64), Some(0.04_f64)]);
    let error_kind = StringArray::from(vec![None::<&str>, None]);
    let beta = Float32Array::from(vec![Some(0.4_f32), Some(0.2_f32)]);
    // FE row carries no SE (back-calculated from cells); score row does.
    let standard_error = Float32Array::from(vec![None, Some(0.05_f32)]);
    let regression_type = StringArray::from(vec!["FisherExact", "ScoreTest"]);

    // Count columns. Row 0 (FE) sets the 2x2 cells + min_cell_count; row 1
    // (score) leaves the cells at whatever the null-model path would emit.
    let counts: [(&str, [i64; 2]); 10] = [
        ("n_samples", [1000, 2000]),
        ("n_cases", [100, 200]),
        ("n_controls", [900, 1800]),
        ("n_alt_alleles", [50, 400]),
        ("n_ref_alleles", [1950, 3600]),
        ("n_alt_cases", [10, 40]),
        ("n_alt_controls", [20, 60]),
        ("n_ref_cases", [30, 160]),
        ("n_ref_controls", [40, 240]),
        ("min_cell_count", [10, 40]),
    ];

    let mut fields: Vec<Field> = vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, false),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(variant_id),
        Arc::new(position),
        Arc::new(p_value),
        Arc::new(error_kind),
        Arc::new(beta),
        Arc::new(standard_error),
        Arc::new(regression_type),
        Arc::new(StringArray::from(vec!["G", "T"])),
    ];
    for (name, vals) in counts {
        fields.push(Field::new(name, count_dt.clone(), false));
        let arr: ArrayRef = match count_dt {
            DataType::UInt32 => Arc::new(UInt32Array::from(vec![vals[0] as u32, vals[1] as u32])),
            DataType::Int64 => Arc::new(Int64Array::from(vec![vals[0], vals[1]])),
            ref other => panic!("unsupported count dt for test: {other:?}"),
        };
        arrays.push(arr);
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).expect("valid batch")
}

#[test]
fn meta_arrow_batch_round_trips_fisher_exact_cells_and_keeps_a_stored_score_se() {
    use crate::meta::contribution::MetaContribution;

    let batch = projected_batch(DataType::UInt32);
    let plan = MetaColumnPlan::resolve(batch.schema().as_ref(), "test").expect("plan");
    let view = MetaArrowBatch::from_batch(&batch, &plan).expect("from_batch");
    let phe: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let rows: Vec<MetaInputRow> = view.iter("pop1", &phe, &chrom).collect();
    assert_eq!(rows.len(), 2);

    // Row 0: Fisher-exact. Cells and min_cell_count must survive the
    // projection. The stored SE is null.
    let fe = &rows[0];
    assert_eq!(fe.regression_type, RegressionType::FisherExact);
    assert_eq!(fe.standard_error, None);
    assert_eq!(fe.n_alt_cases, 10);
    assert_eq!(fe.n_alt_controls, 20);
    assert_eq!(fe.n_ref_cases, 30);
    assert_eq!(fe.n_ref_controls, 40);
    assert_eq!(fe.min_cell_count, 10);
    assert_eq!(fe.beta, Some(0.4_f32));
    assert_eq!(fe.effect_allele, Some("G"));

    // Row 1: score row keeps its own SE.
    let score = &rows[1];
    assert_eq!(score.effect_allele, Some("T"));
    assert_eq!(score.regression_type, RegressionType::ScoreTest);
    assert_eq!(score.standard_error, Some(0.05_f32));
    let sc = MetaContribution::from_input_row(score, 1).expect("score row poolable");
    assert_eq!(sc.se, 0.05_f32);
}

/// Replay-shaped rows: a null `p_value` cell is not usable, a finite
/// headline still is, and an unknown `error_kind` string is not clean.
#[test]
fn meta_arrow_batch_does_not_pool_a_null_headline_or_unknown_kind() {
    use crate::meta::contribution::{ContributionOutcome, MetaContribution};
    use arrow::array::{Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{Field, Schema};

    let variant_id = StringArray::from(vec!["chr1:100:A:G", "chr1:200:C:T", "chr1:300:G:A"]);
    let position = UInt32Array::from(vec![100u32, 200, 300]);
    let p_value = Float64Array::from(vec![None, Some(0.04_f64), Some(0.01_f64)]);
    let error_kind = StringArray::from(vec![None::<&str>, None, Some("not_a_real_kind")]);
    let beta = Float32Array::from(vec![Some(0.4_f32), Some(0.2_f32), Some(0.3_f32)]);
    let standard_error = Float32Array::from(vec![Some(0.05_f32), Some(0.05_f32), Some(0.05_f32)]);
    let regression_type = StringArray::from(vec!["ScoreTest", "ScoreTest", "ScoreTest"]);
    let counts = UInt32Array::from(vec![10u32, 10, 10]);
    let mut fields = vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, false),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(variant_id),
        Arc::new(position),
        Arc::new(p_value),
        Arc::new(error_kind),
        Arc::new(beta),
        Arc::new(standard_error),
        Arc::new(regression_type),
        Arc::new(StringArray::from(vec!["G", "T", "A"])),
    ];
    for name in [
        "n_samples",
        "n_cases",
        "n_controls",
        "n_alt_alleles",
        "n_ref_alleles",
        "n_alt_cases",
        "n_alt_controls",
        "n_ref_cases",
        "n_ref_controls",
        "min_cell_count",
    ] {
        fields.push(Field::new(name, DataType::UInt32, false));
        arrays.push(Arc::new(counts.clone()));
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap();
    let plan = MetaColumnPlan::resolve(batch.schema().as_ref(), "test").unwrap();
    let view = MetaArrowBatch::from_batch(&batch, &plan).unwrap();
    let phe: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let rows: Vec<MetaInputRow> = view.iter("pop1", &phe, &chrom).collect();

    assert!(rows[0].p_value.is_nan());
    assert_eq!(rows[0].error_kind, None);
    assert!(!rows[0].unrecognized_error_kind);
    assert!(matches!(
        MetaContribution::classify(&rows[0], 0, 0),
        ContributionOutcome::NullHeadline
    ));
    assert!(matches!(
        MetaContribution::classify(&rows[1], 0, 0),
        ContributionOutcome::Usable { .. }
    ));
    assert!(rows[2].unrecognized_error_kind);
    assert_eq!(rows[2].error_kind, None);
    assert!(matches!(
        MetaContribution::classify(&rows[2], 0, 0),
        ContributionOutcome::NullHeadline
    ));
}

/// Lifecycle / reduced-schema files omit both columns. Absence is not a
/// null headline: finite beta and SE still pool.
#[test]
fn meta_arrow_batch_pools_when_headline_columns_are_absent() {
    use crate::meta::contribution::{ContributionOutcome, MetaContribution};

    let batch = projected_batch_with(false, false, "LinearRegression", vec![None], vec![None]);
    let plan = MetaColumnPlan::resolve(batch.schema().as_ref(), "test").unwrap();
    assert!(plan.p_value.is_none());
    assert!(plan.error_kind.is_none());
    let view = MetaArrowBatch::from_batch(&batch, &plan).unwrap();
    let phe: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let rows: Vec<MetaInputRow> = view.iter("pop1", &phe, &chrom).collect();
    assert_eq!(rows[0].regression_type, RegressionType::LinearRegression);
    assert!(rows[0].p_value.is_finite());
    assert!(rows[0].p_value_absent);
    assert_eq!(rows[0].error_kind, None);
    assert!(!rows[0].unrecognized_error_kind);
    assert!(matches!(
        MetaContribution::classify(&rows[0], 0, 0),
        ContributionOutcome::Usable { .. }
    ));
}

/// A reduced file can omit `p_value` and the stored SE. Replay stores `1`
/// so the missing column is not a null headline. That stand-in is not a
/// Fisher's exact statistic, so the p-arm drops the row.
#[test]
fn meta_arrow_batch_does_not_invert_an_absent_fisher_p_value() {
    use crate::meta::contribution::{ContributionOutcome, FisherSeResolution, MetaContribution};

    let batch = fisher_batch_without_p_or_se();
    let plan = MetaColumnPlan::resolve(batch.schema().as_ref(), "test").unwrap();
    let view = MetaArrowBatch::from_batch(&batch, &plan).unwrap();
    let phe: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let rows: Vec<MetaInputRow> = view.iter("pop1", &phe, &chrom).collect();
    assert!(rows[0].p_value_absent);
    assert_eq!(rows[0].p_value, 1.0);
    assert!(rows[0].standard_error.is_none());
    assert!(matches!(
        MetaContribution::classify(&rows[0], 0, 0),
        ContributionOutcome::NoUsableStandardError {
            fisher_resolution: Some(FisherSeResolution::DroppedFromP),
            ..
        }
    ));
}

/// A file that wrote `p_value` and left the cell null is a null headline
/// even when `error_kind` was omitted from the schema.
#[test]
fn meta_arrow_batch_drops_a_null_p_value_when_error_kind_is_absent() {
    use crate::meta::contribution::{ContributionOutcome, MetaContribution};

    let batch = projected_batch_with(true, false, "ScoreTest", vec![None], vec![None]);
    let plan = MetaColumnPlan::resolve(batch.schema().as_ref(), "test").unwrap();
    let view = MetaArrowBatch::from_batch(&batch, &plan).unwrap();
    let phe: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let rows: Vec<MetaInputRow> = view.iter("pop1", &phe, &chrom).collect();
    assert!(rows[0].p_value.is_nan());
    assert_eq!(rows[0].error_kind, None);
    assert!(matches!(
        MetaContribution::classify(&rows[0], 0, 0),
        ContributionOutcome::NullHeadline
    ));
}

/// `error_kind` still gates pooling when the file never wrote `p_value`.
#[test]
fn meta_arrow_batch_applies_error_kind_when_p_value_is_absent() {
    use crate::meta::contribution::{ContributionOutcome, MetaContribution};

    let salvage = projected_batch_with(
        false,
        true,
        "FisherExact",
        vec![None],
        vec![Some("score_computation")],
    );
    let salvage_plan = MetaColumnPlan::resolve(salvage.schema().as_ref(), "test").unwrap();
    let salvage_view = MetaArrowBatch::from_batch(&salvage, &salvage_plan).unwrap();
    let phe: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let salvage_rows: Vec<MetaInputRow> = salvage_view.iter("pop1", &phe, &chrom).collect();
    assert_eq!(salvage_rows[0].regression_type, RegressionType::FisherExact);
    assert_eq!(
        salvage_rows[0].error_kind,
        Some(crate::entities::GwasErrorKind::ScoreComputation)
    );
    assert!(salvage_rows[0].p_value.is_finite());
    assert!(matches!(
        MetaContribution::classify(&salvage_rows[0], 0, 0),
        ContributionOutcome::NullHeadline
    ));

    let caveat = projected_batch_with(
        false,
        true,
        "ScoreTest",
        vec![None],
        vec![Some("spa_correction_failed")],
    );
    let caveat_plan = MetaColumnPlan::resolve(caveat.schema().as_ref(), "test").unwrap();
    let caveat_view = MetaArrowBatch::from_batch(&caveat, &caveat_plan).unwrap();
    let caveat_rows: Vec<MetaInputRow> = caveat_view.iter("pop1", &phe, &chrom).collect();
    assert_eq!(caveat_rows[0].regression_type, RegressionType::ScoreTest);
    assert!(matches!(
        MetaContribution::classify(&caveat_rows[0], 0, 0),
        ContributionOutcome::Usable { .. }
    ));
}

/// A finite headline with no kind column is the pre-change finished row.
#[test]
fn meta_arrow_batch_pools_a_finite_p_value_when_error_kind_is_absent() {
    use crate::meta::contribution::{ContributionOutcome, MetaContribution};

    let batch = projected_batch_with(true, false, "ScoreTest", vec![Some(0.04)], vec![None]);
    let plan = MetaColumnPlan::resolve(batch.schema().as_ref(), "test").unwrap();
    let view = MetaArrowBatch::from_batch(&batch, &plan).unwrap();
    let phe: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let rows: Vec<MetaInputRow> = view.iter("pop1", &phe, &chrom).collect();
    assert_eq!(rows[0].p_value, 0.04);
    assert_eq!(rows[0].error_kind, None);
    assert!(matches!(
        MetaContribution::classify(&rows[0], 0, 0),
        ContributionOutcome::Usable { .. }
    ));
}

/// One reduced-schema row. `p_values` / `kinds` are ignored when the
/// matching column is omitted, so a caller cannot accidentally project a
/// column the schema does not have.
fn projected_batch_with(
    include_p_value: bool,
    include_error_kind: bool,
    regression_type: &str,
    p_values: Vec<Option<f64>>,
    kinds: Vec<Option<&str>>,
) -> RecordBatch {
    use arrow::array::{Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{Field, Schema};

    let n = p_values.len();
    assert_eq!(kinds.len(), n);
    let mut fields = vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec!["chr1:100:A:G"; n])),
        Arc::new(UInt32Array::from(vec![100u32; n])),
    ];
    if include_p_value {
        fields.push(Field::new("p_value", DataType::Float64, true));
        arrays.push(Arc::new(Float64Array::from(p_values)));
    }
    if include_error_kind {
        fields.push(Field::new("error_kind", DataType::Utf8, true));
        arrays.push(Arc::new(StringArray::from(kinds)));
    }
    fields.push(Field::new("beta", DataType::Float32, true));
    fields.push(Field::new("standard_error", DataType::Float32, true));
    fields.push(Field::new("regression_type", DataType::Utf8, false));
    fields.push(Field::new("effect_allele", DataType::Utf8, false));
    arrays.push(Arc::new(Float32Array::from(vec![Some(0.2_f32); n])));
    arrays.push(Arc::new(Float32Array::from(vec![Some(0.05_f32); n])));
    arrays.push(Arc::new(StringArray::from(vec![regression_type; n])));
    arrays.push(Arc::new(StringArray::from(vec!["G"; n])));
    let counts = UInt32Array::from(vec![10u32; n]);
    for name in [
        "n_samples",
        "n_cases",
        "n_controls",
        "n_alt_alleles",
        "n_ref_alleles",
        "n_alt_cases",
        "n_alt_controls",
        "n_ref_cases",
        "n_ref_controls",
        "min_cell_count",
    ] {
        fields.push(Field::new(name, DataType::UInt32, false));
        arrays.push(Arc::new(counts.clone()));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
}

/// One Fisher's exact row whose file omitted `p_value` and stored a null SE.
fn fisher_batch_without_p_or_se() -> RecordBatch {
    use arrow::array::{Float32Array, StringArray, UInt32Array};
    use arrow::datatypes::{Field, Schema};

    let mut fields = vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, false),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec!["chr1:100:A:G"])),
        Arc::new(UInt32Array::from(vec![100u32])),
        Arc::new(Float32Array::from(vec![Some(0.2_f32)])),
        Arc::new(Float32Array::from(vec![None])),
        Arc::new(StringArray::from(vec!["FisherExact"])),
        Arc::new(StringArray::from(vec!["G"])),
    ];
    let counts = UInt32Array::from(vec![10u32]);
    for name in [
        "n_samples",
        "n_cases",
        "n_controls",
        "n_alt_alleles",
        "n_ref_alleles",
        "n_alt_cases",
        "n_alt_controls",
        "n_ref_cases",
        "n_ref_controls",
        "min_cell_count",
    ] {
        fields.push(Field::new(name, DataType::UInt32, false));
        arrays.push(Arc::new(counts.clone()));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
}

#[test]
fn meta_arrow_batch_reads_legacy_int64_count_columns() {
    // Older GWAS Parquet stored counts as Int64. `CountView` must decode
    // the 2x2 cells and min_cell_count at that width.
    let batch = projected_batch(DataType::Int64);
    let plan = MetaColumnPlan::resolve(batch.schema().as_ref(), "test").expect("plan");
    let view = MetaArrowBatch::from_batch(&batch, &plan).expect("from_batch int64");
    let phe: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let rows: Vec<MetaInputRow> = view.iter("pop1", &phe, &chrom).collect();

    let fe = &rows[0];
    assert_eq!(fe.regression_type, RegressionType::FisherExact);
    assert_eq!(fe.n_alt_cases, 10);
    assert_eq!(fe.n_alt_controls, 20);
    assert_eq!(fe.n_ref_cases, 30);
    assert_eq!(fe.n_ref_controls, 40);
    assert_eq!(fe.min_cell_count, 10);
}

#[test]
fn parse_regression_type_round_trips_every_label() {
    // `parse_regression_type` is `RegressionType::parse_label`, with a
    // blank or unknown cell mapped to `None`. This walks `ALL`. A variant
    // left out of that array is not seen here.
    for rt in RegressionType::ALL {
        assert_eq!(
            parse_regression_type(rt.label()),
            (rt.clone(), false),
            "regression type {:?} (label {:?}) did not round-trip through parse_regression_type",
            rt,
            rt.label()
        );
    }
}

#[test]
fn a_null_regression_type_cell_is_unrecognized() {
    use arrow::array::{Float32Array, Float64Array, UInt32Array};
    use arrow::datatypes::{Field, Schema};

    let n = 1;
    let schema = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, true),
        Field::new("effect_allele", DataType::Utf8, false),
        Field::new("n_samples", DataType::UInt32, false),
        Field::new("n_cases", DataType::UInt32, false),
        Field::new("n_controls", DataType::UInt32, false),
        Field::new("n_alt_alleles", DataType::UInt32, false),
        Field::new("n_ref_alleles", DataType::UInt32, false),
        Field::new("n_alt_cases", DataType::UInt32, false),
        Field::new("n_alt_controls", DataType::UInt32, false),
        Field::new("n_ref_cases", DataType::UInt32, false),
        Field::new("n_ref_controls", DataType::UInt32, false),
        Field::new("min_cell_count", DataType::UInt32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["chr1:1:A:G"])),
            Arc::new(UInt32Array::from(vec![1u32])),
            Arc::new(Float64Array::from(vec![Some(0.04_f64)])),
            Arc::new(StringArray::from(vec![None::<&str>])),
            Arc::new(Float32Array::from(vec![Some(0.2_f32)])),
            Arc::new(Float32Array::from(vec![Some(0.05_f32)])),
            Arc::new(StringArray::from(vec![None::<&str>])),
            Arc::new(StringArray::from(vec!["G"])),
            Arc::new(UInt32Array::from(vec![1000u32; n])),
            Arc::new(UInt32Array::from(vec![100u32; n])),
            Arc::new(UInt32Array::from(vec![900u32; n])),
            Arc::new(UInt32Array::from(vec![200u32; n])),
            Arc::new(UInt32Array::from(vec![1800u32; n])),
            Arc::new(UInt32Array::from(vec![20u32; n])),
            Arc::new(UInt32Array::from(vec![180u32; n])),
            Arc::new(UInt32Array::from(vec![80u32; n])),
            Arc::new(UInt32Array::from(vec![720u32; n])),
            Arc::new(UInt32Array::from(vec![20u32; n])),
        ],
    )
    .expect("batch");
    let plan = MetaColumnPlan::resolve(batch.schema().as_ref(), "test").expect("plan");
    let view = MetaArrowBatch::from_batch(&batch, &plan).expect("view");
    let phe: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let rows: Vec<MetaInputRow> = view.iter("pop1", &phe, &chrom).collect();
    assert_eq!(rows[0].regression_type, RegressionType::None);
    assert!(rows[0].unrecognized_regression_type);
}

/// The writer dictionary-encodes `regression_type` and `error_kind`.
/// The view casts those columns to Utf8 and reads the labels. A cast
/// that does not produce `StringArray` is an error from `from_batch`.
#[test]
fn a_dictionary_encoded_type_column_is_read() {
    use arrow::array::DictionaryArray;
    use arrow::datatypes::{Field, Int32Type, Schema};

    let n = 1;
    let regression: DictionaryArray<Int32Type> = vec![Some("ScoreTest")].into_iter().collect();
    let error_kind: DictionaryArray<Int32Type> = vec![None::<&str>].into_iter().collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", error_kind.data_type().clone(), true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", regression.data_type().clone(), true),
        Field::new("effect_allele", DataType::Utf8, false),
        Field::new("n_samples", DataType::UInt32, false),
        Field::new("n_cases", DataType::UInt32, false),
        Field::new("n_controls", DataType::UInt32, false),
        Field::new("n_alt_alleles", DataType::UInt32, false),
        Field::new("n_ref_alleles", DataType::UInt32, false),
        Field::new("n_alt_cases", DataType::UInt32, false),
        Field::new("n_alt_controls", DataType::UInt32, false),
        Field::new("n_ref_cases", DataType::UInt32, false),
        Field::new("n_ref_controls", DataType::UInt32, false),
        Field::new("min_cell_count", DataType::UInt32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["chr1:1:A:G"])),
            Arc::new(UInt32Array::from(vec![1u32])),
            Arc::new(Float64Array::from(vec![Some(0.04_f64)])),
            Arc::new(error_kind),
            Arc::new(Float32Array::from(vec![Some(0.2_f32)])),
            Arc::new(Float32Array::from(vec![Some(0.05_f32)])),
            Arc::new(regression),
            Arc::new(StringArray::from(vec!["G"])),
            Arc::new(UInt32Array::from(vec![1000u32; n])),
            Arc::new(UInt32Array::from(vec![100u32; n])),
            Arc::new(UInt32Array::from(vec![900u32; n])),
            Arc::new(UInt32Array::from(vec![200u32; n])),
            Arc::new(UInt32Array::from(vec![1800u32; n])),
            Arc::new(UInt32Array::from(vec![20u32; n])),
            Arc::new(UInt32Array::from(vec![180u32; n])),
            Arc::new(UInt32Array::from(vec![80u32; n])),
            Arc::new(UInt32Array::from(vec![720u32; n])),
            Arc::new(UInt32Array::from(vec![20u32; n])),
        ],
    )
    .expect("batch");
    let plan = MetaColumnPlan::resolve(batch.schema().as_ref(), "test").expect("plan");
    let view = MetaArrowBatch::from_batch(&batch, &plan).expect("dictionary view");
    let phe: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let rows: Vec<MetaInputRow> = view.iter("pop1", &phe, &chrom).collect();
    assert_eq!(rows[0].regression_type, RegressionType::ScoreTest);
    assert!(!rows[0].unrecognized_regression_type);
    assert!(rows[0].error_kind.is_none());
}

/// A null or empty `effect_allele` cell does not fail the file. The row is
/// read with no usable allele, and the shared gate counts it in
/// `n_dropped_no_allele` instead of pooling it.
#[test]
fn a_null_or_empty_effect_allele_cell_is_a_row_with_no_allele() {
    use arrow::array::{Float32Array, Float64Array, UInt32Array};
    use arrow::datatypes::{Field, Schema};

    let schema = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, true),
        Field::new("n_samples", DataType::UInt32, false),
        Field::new("n_cases", DataType::UInt32, false),
        Field::new("n_controls", DataType::UInt32, false),
        Field::new("n_alt_alleles", DataType::UInt32, false),
        Field::new("n_ref_alleles", DataType::UInt32, false),
        Field::new("n_alt_cases", DataType::UInt32, false),
        Field::new("n_alt_controls", DataType::UInt32, false),
        Field::new("n_ref_cases", DataType::UInt32, false),
        Field::new("n_ref_controls", DataType::UInt32, false),
        Field::new("min_cell_count", DataType::UInt32, false),
    ]));
    let counts = UInt32Array::from(vec![10u32; 3]);
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![
                "chr1:10:A:G",
                "chr1:20:A:G",
                "chr1:30:A:G",
            ])),
            Arc::new(UInt32Array::from(vec![10u32, 20, 30])),
            Arc::new(Float64Array::from(vec![Some(0.04_f64); 3])),
            Arc::new(Float32Array::from(vec![Some(0.1_f32); 3])),
            Arc::new(Float32Array::from(vec![Some(0.05_f32); 3])),
            Arc::new(StringArray::from(vec!["ScoreTest"; 3])),
            Arc::new(StringArray::from(vec![Some("A"), None, Some("")])),
            Arc::new(counts.clone()),
            Arc::new(counts.clone()),
            Arc::new(counts.clone()),
            Arc::new(counts.clone()),
            Arc::new(counts.clone()),
            Arc::new(counts.clone()),
            Arc::new(counts.clone()),
            Arc::new(counts.clone()),
            Arc::new(counts.clone()),
            Arc::new(counts),
        ],
    )
    .expect("batch");
    let plan = MetaColumnPlan::resolve(batch.schema().as_ref(), "cohort.parquet").expect("plan");
    let view = MetaArrowBatch::from_batch(&batch, &plan).expect("a missing allele opens");
    let phe: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let rows: Vec<MetaInputRow> = view.iter("pop1", &phe, &chrom).collect();
    assert_eq!(
        rows.iter().map(|row| row.effect_allele).collect::<Vec<_>>(),
        [Some("A"), None, Some("")]
    );
    let mut counters = crate::meta::sink::MetaCounters::default();
    let admitted: Vec<_> = rows
        .iter()
        .map(|row| {
            crate::meta::contribution::admit_row(
                row,
                0,
                &mut counters,
                0,
                crate::meta::contribution::CohortAdmission::OFF,
                &crate::meta::regression_allowlist::RegressionAllowlist::DEFAULT,
            )
            .map(|(_, allele)| allele)
        })
        .collect();
    assert_eq!(admitted, [Some("A"), None, None]);
    assert_eq!(counters.n_dropped_no_allele, 2);
}

#[test]
fn parse_regression_type_unknown_and_blank_are_none() {
    assert_eq!(
        parse_regression_type("not-a-type"),
        (RegressionType::None, true)
    );
    assert_eq!(parse_regression_type(""), (RegressionType::None, true));
    // The writer emits the exact label. Case and padding stay unrecognized
    // so a hand-edited cell cannot silently join the named type.
    for text in ["none", "NONE", "None ", " SPA"] {
        assert_eq!(
            parse_regression_type(text),
            (RegressionType::None, true),
            "{text}"
        );
    }
    assert_eq!(parse_regression_type("None"), (RegressionType::None, false));
    assert_eq!(parse_regression_type("SPA"), (RegressionType::SPA, false));
}
