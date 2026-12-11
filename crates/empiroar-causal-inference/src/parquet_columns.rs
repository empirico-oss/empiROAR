//! Column access shared by this crate's parquet *input* readers.
//!
//! Both supplied inputs — the trait-correlation matrix `P` and the instrument
//! allowlist — are files somebody else wrote, so neither can assume the layout
//! empiroar's own writers use.
//!
//! # Why a string column is three types
//!
//! Arrow spells a UTF-8 column three ways, and which one a file carries is a property
//! of the *writer*, not of the data: `arrow-rs` emits `Utf8`, **polars emits
//! `LargeUtf8`**, and newer writers emit `Utf8View`. Accepting only `Utf8` therefore
//! rejects a file for its offset width rather than its contents — and polars is the
//! tool this crate's own user guide recommends for building an allowlist, so the
//! narrow version refused the file the documentation told the reader to produce.
//!
//! [`StringColumn`] holds whichever arrived and reads through it. An `Arc`-backed
//! clone rather than a cast to a single type: casting allocates a copy of every batch,
//! which at allowlist scale (~1.5M rows) is a copy of the whole column for nothing.
//!
//! # What is deliberately still strict
//!
//! Only string types are accepted. `arrow::compute::cast` would happily turn a
//! `Float64` column into text, so an unconditional cast would accept `100.0` as a
//! variant id — a file that is wrong in a way no later validation can see. The check
//! is on *being a string*, not on which string.
//!
//! Numeric columns stay `Float64`-only. Unlike the string layouts, no common writer
//! emits `Float32` for a correlation without being asked to, so widening that has no
//! file behind it.
//!
//! # Errors are details, not kinds
//!
//! Each function returns the failure as a `String` for the caller to wrap in its own
//! [`CausalError`](crate::error::CausalError) variant: which input failed is the
//! reader's fact, and naming the file is too. This module owns only what a usable
//! column is.

use arrow::array::{Array, Float64Array, LargeStringArray, StringArray, StringViewArray};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;

/// A UTF-8 column in whichever of Arrow's three layouts the writer chose.
#[derive(Debug)]
pub(crate) enum StringColumn {
    Utf8(StringArray),
    LargeUtf8(LargeStringArray),
    Utf8View(StringViewArray),
}

impl StringColumn {
    /// Take column `index`, named `name` for the error message.
    pub(crate) fn read(batch: &RecordBatch, index: usize, name: &str) -> Result<Self, String> {
        let column = batch.column(index);
        // Downcast rather than match on `data_type()` then unwrap: the cast is what
        // actually has to succeed, so making it the test leaves no unreachable arm.
        if let Some(array) = column.as_any().downcast_ref::<StringArray>() {
            Ok(StringColumn::Utf8(array.clone()))
        } else if let Some(array) = column.as_any().downcast_ref::<LargeStringArray>() {
            Ok(StringColumn::LargeUtf8(array.clone()))
        } else if let Some(array) = column.as_any().downcast_ref::<StringViewArray>() {
            Ok(StringColumn::Utf8View(array.clone()))
        } else {
            Err(format!(
                "column '{name}' is {:?}, expected a string column ({:?}, {:?}, or {:?})",
                column.data_type(),
                DataType::Utf8,
                DataType::LargeUtf8,
                DataType::Utf8View
            ))
        }
    }

    pub(crate) fn is_null(&self, row: usize) -> bool {
        match self {
            StringColumn::Utf8(array) => array.is_null(row),
            StringColumn::LargeUtf8(array) => array.is_null(row),
            StringColumn::Utf8View(array) => array.is_null(row),
        }
    }

    pub(crate) fn value(&self, row: usize) -> &str {
        match self {
            StringColumn::Utf8(array) => array.value(row),
            StringColumn::LargeUtf8(array) => array.value(row),
            StringColumn::Utf8View(array) => array.value(row),
        }
    }
}

/// A `Float64` column, cloned rather than cast — see the module docs on why this one
/// is not widened.
pub(crate) fn float64_column(
    batch: &RecordBatch,
    index: usize,
    name: &str,
) -> Result<Float64Array, String> {
    let column = batch.column(index);
    column
        .as_any()
        .downcast_ref::<Float64Array>()
        .cloned()
        .ok_or_else(|| {
            format!(
                "column '{name}' is {:?}, expected {:?}",
                column.data_type(),
                DataType::Float64
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow::array::{
        Float64Builder, LargeStringBuilder, StringBuilder, StringViewBuilder, UInt32Builder,
    };
    use arrow::datatypes::{Field, Schema};

    fn one_column_batch(
        name: &str,
        data_type: DataType,
        array: arrow::array::ArrayRef,
    ) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new(name, data_type, true)]));
        RecordBatch::try_new(schema, vec![array]).expect("fixture batch")
    }

    /// The three layouts read identically, which is the whole point: a caller cannot
    /// tell which one it got.
    #[test]
    fn every_string_layout_reads_the_same_values() {
        let mut utf8 = StringBuilder::new();
        utf8.append_value("bmi");
        utf8.append_null();
        let mut large = LargeStringBuilder::new();
        large.append_value("bmi");
        large.append_null();
        let mut view = StringViewBuilder::new();
        view.append_value("bmi");
        view.append_null();

        let batches = [
            one_column_batch("id", DataType::Utf8, Arc::new(utf8.finish())),
            one_column_batch("id", DataType::LargeUtf8, Arc::new(large.finish())),
            one_column_batch("id", DataType::Utf8View, Arc::new(view.finish())),
        ];
        for batch in batches {
            let layout = batch.schema().field(0).data_type().clone();
            let column = StringColumn::read(&batch, 0, "id")
                .unwrap_or_else(|e| panic!("{layout:?} should be a string column: {e}"));
            assert_eq!(column.value(0), "bmi", "{layout:?}");
            assert!(!column.is_null(0), "{layout:?}");
            assert!(column.is_null(1), "{layout:?}");
        }
    }

    /// The strictness that survives: a numeric column is refused rather than rendered
    /// as text, because `100` is not a trait id and nothing downstream could tell.
    #[test]
    fn a_numeric_column_is_not_a_string_column() {
        let mut numbers = UInt32Builder::new();
        numbers.append_value(100);
        let batch = one_column_batch("id", DataType::UInt32, Arc::new(numbers.finish()));

        let message = StringColumn::read(&batch, 0, "id").expect_err("must refuse");
        assert!(message.contains("expected a string column"), "{message}");
        assert!(message.contains("UInt32"), "{message}");
    }

    #[test]
    fn a_float64_column_reads_and_a_string_one_is_refused() {
        let mut values = Float64Builder::new();
        values.append_value(0.25);
        let batch = one_column_batch("r", DataType::Float64, Arc::new(values.finish()));
        let column = float64_column(&batch, 0, "r").expect("float64 reads");
        assert_eq!(column.value(0), 0.25);

        let mut text = StringBuilder::new();
        text.append_value("0.25");
        let batch = one_column_batch("r", DataType::Utf8, Arc::new(text.finish()));
        let message = float64_column(&batch, 0, "r").expect_err("must refuse");
        assert!(message.contains("expected"), "{message}");
    }
}
