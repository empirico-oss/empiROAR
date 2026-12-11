//! Assemble a [`RecordBatch`] by column name.

use crate::error::{ParquetWriteError, SchemaError};
use arrow::array::ArrayRef;
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use std::collections::HashMap;
use std::sync::Arc;

/// Build a [`RecordBatch`] keyed by column *name* rather than position.
///
/// `RecordBatch::try_new(schema, columns)` requires the `Vec<ArrayRef>` to be in
/// `schema.fields()` order, checked only at runtime and only when the types
/// happen to differ — two adjacent `Float64` columns swapped by an edit produce
/// a valid batch with silently transposed data. Several record types end in
/// twenty-plus consecutive `Arc::new(builder.finish())` entries where that is a
/// live hazard.
///
/// Errors name any missing, unknown, or duplicated column. The cost is one
/// `HashMap` over ~20 entries per *batch*, not per row.
///
/// Limitation worth stating: `&str` keys mean a typo is a runtime error, not a
/// compile error. The win is turning a silent column shift into a named failure,
/// not compile-time safety.
pub fn record_batch_by_name(
    schema: &Arc<Schema>,
    columns: Vec<(&str, ArrayRef)>,
) -> Result<RecordBatch, ParquetWriteError> {
    let mut by_name: HashMap<&str, ArrayRef> = HashMap::with_capacity(columns.len());
    for (name, array) in columns {
        if by_name.insert(name, array).is_some() {
            return Err(SchemaError::DuplicateColumn {
                column: name.to_string(),
            }
            .into());
        }
    }

    let mut ordered: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        let array =
            by_name
                .remove(field.name().as_str())
                .ok_or_else(|| SchemaError::MissingColumn {
                    column: field.name().clone(),
                })?;
        ordered.push(array);
    }

    if let Some(unknown) = by_name.keys().min() {
        return Err(SchemaError::UnknownColumn {
            column: (*unknown).to_string(),
        }
        .into());
    }

    Ok(RecordBatch::try_new(schema.clone(), ordered)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Float64Array, StringArray};
    use arrow::datatypes::{DataType, Field};

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("variant_id", DataType::Utf8, false),
            Field::new("beta", DataType::Float64, false),
            Field::new("standard_error", DataType::Float64, false),
        ]))
    }

    fn ids() -> ArrayRef {
        Arc::new(StringArray::from(vec!["v1", "v2"]))
    }

    fn betas() -> ArrayRef {
        Arc::new(Float64Array::from(vec![0.1, 0.2]))
    }

    fn errors() -> ArrayRef {
        Arc::new(Float64Array::from(vec![0.01, 0.02]))
    }

    #[test]
    fn orders_columns_by_schema_regardless_of_argument_order() {
        // The hazard being removed: `beta` and `standard_error` are both
        // Float64, so a positional swap would build a valid batch with
        // transposed data.
        let batch = record_batch_by_name(
            &schema(),
            vec![
                ("standard_error", errors()),
                ("beta", betas()),
                ("variant_id", ids()),
            ],
        )
        .unwrap();

        assert_eq!(batch.schema(), schema());
        let beta = batch
            .column(1)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(beta.value(0), 0.1);
    }

    #[test]
    fn names_the_missing_column() {
        let err = record_batch_by_name(&schema(), vec![("variant_id", ids()), ("beta", betas())])
            .unwrap_err();
        assert!(err.to_string().contains("standard_error"), "message: {err}");
    }

    #[test]
    fn names_an_unknown_column() {
        let err = record_batch_by_name(
            &schema(),
            vec![
                ("variant_id", ids()),
                ("beta", betas()),
                ("standard_error", errors()),
                ("se", errors()),
            ],
        )
        .unwrap_err();
        assert!(err.to_string().contains("'se'"), "message: {err}");
    }

    #[test]
    fn rejects_a_duplicated_column() {
        let err = record_batch_by_name(
            &schema(),
            vec![
                ("variant_id", ids()),
                ("beta", betas()),
                ("beta", betas()),
                ("standard_error", errors()),
            ],
        )
        .unwrap_err();
        assert!(err.to_string().contains("more than once"), "message: {err}");
    }

    #[test]
    fn propagates_arrow_type_and_length_mismatches() {
        let short: ArrayRef = Arc::new(Float64Array::from(vec![0.1]));
        let err = record_batch_by_name(
            &schema(),
            vec![
                ("variant_id", ids()),
                ("beta", short),
                ("standard_error", errors()),
            ],
        )
        .unwrap_err();
        assert!(matches!(err, ParquetWriteError::Arrow(_)), "got {err:?}");
    }
}
