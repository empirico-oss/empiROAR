//! Typed column views over one projected GWAS `RecordBatch`.
//!
//! `from_batch` resolves widths once per batch. `iter` borrows those views
//! and builds `MetaInputRow`s without a per-row name lookup or cast.

use std::error::Error;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, Float32Array, Float64Array, Int32Array, Int64Array, StringArray, UInt32Array,
    UInt64Array,
};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;

use crate::entities::{GwasErrorKind, RegressionType};
use crate::meta::input_row::MetaInputRow;

use super::arrow_batch::MetaColumnPlan;

/// Column views for the projected meta-relevant subset of an Arrow
/// `RecordBatch` from the GWAS schema. Holds typed `Array` references so
/// `iter()` can build borrowed `MetaInputRow`s without per-row cast.
///
/// The writer dictionary-encodes `regression_type` and `error_kind`. A
/// downcast to `StringArray` fails on that physical type, so those two
/// columns are owned as Utf8. `iter` borrows them after the move, which is
/// the only lifetime that outlives the cast.
pub(super) struct MetaArrowBatch<'a> {
    /// Utf8 `regression_type`. Shared with the batch when it was already Utf8.
    regression_type: ArrayRef,
    /// Utf8 `effect_allele`. Shared with the batch when it was already Utf8.
    /// `iter` yields `None` for a null cell.
    effect_allele: ArrayRef,
    /// Utf8 `error_kind`, present only when the file wrote the column.
    error_kind: Option<ArrayRef>,
    n_rows: usize,
    variant_id: &'a StringArray,
    position: PositionView<'a>,
    p_value: HeadlinePView<'a>,
    chi_square: OptionalF64View<'a>,
    beta: &'a Float32Array,
    standard_error: &'a Float32Array,
    n_samples: CountView<'a>,
    n_cases: CountView<'a>,
    n_controls: CountView<'a>,
    n_alt_alleles: CountView<'a>,
    n_ref_alleles: CountView<'a>,
    n_alt_cases: CountView<'a>,
    n_alt_controls: CountView<'a>,
    n_ref_cases: CountView<'a>,
    n_ref_controls: CountView<'a>,
    min_cell_count: CountView<'a>,
}

/// Position columns in older empiroar Parquet were sometimes Int32/Int64
/// before standardization to UInt32. Tolerate either width on read so the
/// replay path handles legacy outputs without a schema migration.
enum PositionView<'a> {
    UInt32(&'a UInt32Array),
    Int32(&'a Int32Array),
    Int64(&'a Int64Array),
}

impl<'a> PositionView<'a> {
    fn new(arr: &'a ArrayRef) -> Result<Self, Box<dyn Error>> {
        fn cast<T: 'static>(arr: &ArrayRef) -> Result<&T, Box<dyn Error>> {
            arr.as_any()
                .downcast_ref()
                .ok_or_else(|| "column 'position' has unexpected Arrow type".into())
        }
        Ok(match arr.data_type() {
            DataType::UInt32 => PositionView::UInt32(cast(arr)?),
            DataType::Int32 => PositionView::Int32(cast(arr)?),
            DataType::Int64 => PositionView::Int64(cast(arr)?),
            other => {
                return Err(format!("column 'position' has unsupported type {:?}", other).into());
            }
        })
    }

    fn value(&self, i: usize) -> u32 {
        match self {
            PositionView::UInt32(a) => a.value(i),
            PositionView::Int32(a) => a.value(i) as u32,
            PositionView::Int64(a) => a.value(i) as u32,
        }
    }

    /// Smallest [`Self::value`], one pass over the value buffer.
    fn min(&self) -> Option<u32> {
        match self {
            PositionView::UInt32(a) => a.values().iter().copied().min(),
            PositionView::Int32(a) => a.values().iter().map(|&v| v as u32).min(),
            PositionView::Int64(a) => a.values().iter().map(|&v| v as u32).min(),
        }
    }
}

/// Smallest `position` of a projected batch, as [`MetaArrowBatch::iter`]
/// decodes it. Builds no other column view.
pub(super) fn min_position(
    batch: &RecordBatch,
    plan: &MetaColumnPlan,
) -> Result<Option<u32>, Box<dyn Error>> {
    Ok(PositionView::new(batch.column(plan.position))?.min())
}

/// `p_value` is projected only when the file wrote it. `Absent` is one view
/// for the whole batch: the row loop does not scan the schema or allocate.
///
/// The absent sentinel is not a statistic. It exists only so
/// [`crate::entities::emitted_headline_p_value`] keeps the row unless
/// `error_kind` describes the terminal test. It is not copied into meta
/// output (`MetaContribution` has no p-value field). A present null cell is
/// NaN, which that function rejects; the sentinel must stay finite so the
/// two cases do not collapse.
enum HeadlinePView<'a> {
    Present(&'a Float64Array),
    Absent,
}

impl<'a> HeadlinePView<'a> {
    /// Finite stand-in used only when the file has no `p_value` column.
    const ABSENT_SENTINEL: f64 = 1.0;

    #[inline]
    fn value(&self, i: usize) -> f64 {
        match self {
            HeadlinePView::Present(arr) => headline_p_value(arr, i),
            HeadlinePView::Absent => Self::ABSENT_SENTINEL,
        }
    }
}

/// `chi_square` is projected only when the file wrote it. Absence is no
/// statistic: the Firth SE then recovers from `p_value`, or uses the stored
/// SE when the sidecar certified `lrt`.
enum OptionalF64View<'a> {
    Present(&'a Float64Array),
    Absent,
}

impl<'a> OptionalF64View<'a> {
    #[inline]
    fn value(&self, i: usize) -> Option<f64> {
        match self {
            OptionalF64View::Present(arr) => {
                if arr.is_null(i) {
                    None
                } else {
                    Some(arr.value(i))
                }
            }
            OptionalF64View::Absent => None,
        }
    }
}

/// `error_kind` is projected only when the file wrote it. Absence is no kind,
/// not an unrecognized name: a reduced schema cannot express a salvage.
enum ErrorKindView<'a> {
    Present(&'a StringArray),
    Absent,
}

impl<'a> ErrorKindView<'a> {
    #[inline]
    fn parse(&self, i: usize) -> (Option<GwasErrorKind>, bool) {
        match self {
            ErrorKindView::Present(arr) => parse_error_kind(arr, i),
            ErrorKindView::Absent => (None, false),
        }
    }
}

/// Sample/allele counts may be stored as UInt32 (canonical) or Int64
/// (legacy). Same tolerance reasoning as `PositionView`.
enum CountView<'a> {
    UInt32(&'a UInt32Array),
    UInt64(&'a UInt64Array),
    Int32(&'a Int32Array),
    Int64(&'a Int64Array),
}

impl<'a> CountView<'a> {
    fn value(&self, i: usize) -> u32 {
        match self {
            CountView::UInt32(a) => a.value(i),
            CountView::UInt64(a) => a.value(i) as u32,
            CountView::Int32(a) => a.value(i) as u32,
            CountView::Int64(a) => a.value(i) as u32,
        }
    }
}

impl<'a> MetaArrowBatch<'a> {
    /// Build column views from `batch` using column positions pre-resolved in
    /// `plan` (one per file), so no per-batch name->index hash lookup runs on
    /// the hot path. Type dispatch stays per batch because array widths can, in
    /// principle, differ across batches of a legacy file.
    pub(super) fn from_batch(
        batch: &'a RecordBatch,
        plan: &MetaColumnPlan,
    ) -> Result<Self, Box<dyn Error>> {
        /// Utf8 view of a string column. Already-Utf8 shares the batch buffer.
        /// Dictionary and other string types are cast; the owned array outlives
        /// the `StringArray` borrow taken in `iter`.
        fn utf8_column(arr: &ArrayRef, col: &str) -> Result<ArrayRef, Box<dyn Error>> {
            let utf8 = if arr.data_type() == &DataType::Utf8 {
                Arc::clone(arr)
            } else {
                arrow::compute::cast(arr, &DataType::Utf8).map_err(|error| {
                    format!(
                        "column '{col}' has unexpected Arrow type {:?}: {error}",
                        arr.data_type()
                    )
                })?
            };
            if utf8.as_any().downcast_ref::<StringArray>().is_none() {
                return Err(format!(
                    "column '{col}' has unexpected Arrow type {:?}",
                    utf8.data_type()
                )
                .into());
            }
            Ok(utf8)
        }
        fn downcast<'b, T: 'static>(arr: &'b ArrayRef, col: &str) -> Result<&'b T, Box<dyn Error>> {
            arr.as_any()
                .downcast_ref::<T>()
                .ok_or_else(|| -> Box<dyn Error> {
                    format!("column '{}' has unexpected Arrow type", col).into()
                })
        }
        let position = PositionView::new(batch.column(plan.position))?;
        let count_view = |idx: usize, col: &str| -> Result<CountView<'a>, Box<dyn Error>> {
            let arr = batch.column(idx);
            Ok(match arr.data_type() {
                DataType::UInt32 => CountView::UInt32(downcast(arr, col)?),
                DataType::UInt64 => CountView::UInt64(downcast(arr, col)?),
                DataType::Int32 => CountView::Int32(downcast(arr, col)?),
                DataType::Int64 => CountView::Int64(downcast(arr, col)?),
                other => {
                    return Err(format!("column '{}' has unsupported type {:?}", col, other).into());
                }
            })
        };
        let p_value = match plan.p_value {
            Some(idx) => HeadlinePView::Present(downcast(batch.column(idx), "p_value")?),
            None => HeadlinePView::Absent,
        };
        let error_kind = match plan.error_kind {
            Some(idx) => Some(utf8_column(batch.column(idx), "error_kind")?),
            None => None,
        };
        let regression_type = utf8_column(batch.column(plan.regression_type), "regression_type")?;
        let effect_allele = utf8_column(batch.column(plan.effect_allele), "effect_allele")?;
        let chi_square = match plan.chi_square {
            Some(idx) => OptionalF64View::Present(downcast(batch.column(idx), "chi_square")?),
            None => OptionalF64View::Absent,
        };
        Ok(Self {
            regression_type,
            effect_allele,
            error_kind,
            n_rows: batch.num_rows(),
            variant_id: downcast(batch.column(plan.variant_id), "genetic_entity_id")?,
            position,
            p_value,
            chi_square,
            beta: downcast(batch.column(plan.beta), "beta")?,
            standard_error: downcast(batch.column(plan.standard_error), "standard_error")?,
            n_samples: count_view(plan.n_samples, "n_samples")?,
            n_cases: count_view(plan.n_cases, "n_cases")?,
            n_controls: count_view(plan.n_controls, "n_controls")?,
            n_alt_alleles: count_view(plan.n_alt_alleles, "n_alt_alleles")?,
            n_ref_alleles: count_view(plan.n_ref_alleles, "n_ref_alleles")?,
            n_alt_cases: count_view(plan.n_alt_cases, "n_alt_cases")?,
            n_alt_controls: count_view(plan.n_alt_controls, "n_alt_controls")?,
            n_ref_cases: count_view(plan.n_ref_cases, "n_ref_cases")?,
            n_ref_controls: count_view(plan.n_ref_controls, "n_ref_controls")?,
            min_cell_count: count_view(plan.min_cell_count, "min_cell_count")?,
        })
    }

    pub(super) fn iter<'b>(
        &'b self,
        sample_set_id: &'b str,
        phenotype_id: &'b Arc<str>,
        chrom: &'b Arc<str>,
    ) -> impl Iterator<Item = MetaInputRow<'b>> + 'b
    where
        'a: 'b,
    {
        let error_kind_view = match &self.error_kind {
            Some(arr) => ErrorKindView::Present(
                arr.as_any()
                    .downcast_ref::<StringArray>()
                    .expect("error_kind was stored as Utf8"),
            ),
            None => ErrorKindView::Absent,
        };
        let regression_type_col = self
            .regression_type
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("regression_type was stored as Utf8");
        let effect_allele_col = self
            .effect_allele
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("effect_allele was stored as Utf8");
        (0..self.n_rows).map(move |i| {
            let (error_kind, unrecognized_error_kind) = error_kind_view.parse(i);
            let (regression_type, unrecognized_regression_type) =
                parse_regression_type(if regression_type_col.is_null(i) {
                    ""
                } else {
                    regression_type_col.value(i)
                });
            MetaInputRow {
                sample_set_id,
                variant_id: self.variant_id.value(i),
                phenotype_id,
                chrom,
                position: self.position.value(i),
                p_value: self.p_value.value(i),
                p_value_absent: matches!(self.p_value, HeadlinePView::Absent),
                error_kind,
                unrecognized_error_kind,
                beta: array_value_optional(self.beta, i),
                standard_error: array_value_optional(self.standard_error, i),
                chi_square: self.chi_square.value(i),
                regression_type,
                unrecognized_regression_type,
                n_samples: self.n_samples.value(i),
                n_cases: self.n_cases.value(i),
                n_controls: self.n_controls.value(i),
                n_alt_alleles: self.n_alt_alleles.value(i),
                n_ref_alleles: self.n_ref_alleles.value(i),
                n_alt_cases: self.n_alt_cases.value(i),
                n_alt_controls: self.n_alt_controls.value(i),
                n_ref_cases: self.n_ref_cases.value(i),
                n_ref_controls: self.n_ref_controls.value(i),
                min_cell_count: self.min_cell_count.value(i),
                effect_allele: (!effect_allele_col.is_null(i)).then(|| effect_allele_col.value(i)),
            }
        })
    }
}

#[inline]
fn array_value_optional(arr: &Float32Array, i: usize) -> Option<f32> {
    if arr.is_null(i) {
        None
    } else {
        Some(arr.value(i))
    }
}

/// In-memory headline for [`crate::entities::emitted_headline_p_value`].
///
/// A null cell is an emitted null headline (the non-finite case, or a writer
/// that nulled the column). Represent it as NaN so the emit rule returns
/// `None` even when `error_kind` is absent.
#[inline]
fn headline_p_value(arr: &Float64Array, i: usize) -> f64 {
    if arr.is_null(i) {
        f64::NAN
    } else {
        arr.value(i)
    }
}

/// Parse the nullable Utf8 `error_kind` column.
///
/// A null cell is no kind. A non-null name that does not parse is not a clean
/// row: `unrecognized` is true and the row is not pooled. No stand-in kind is
/// invented.
#[inline]
fn parse_error_kind(arr: &StringArray, i: usize) -> (Option<GwasErrorKind>, bool) {
    if arr.is_null(i) {
        return (None, false);
    }
    match GwasErrorKind::from_serde_name(arr.value(i)) {
        Some(kind) => (Some(kind), false),
        None => (None, true),
    }
}

/// Inverse of [`RegressionType::label`] via [`RegressionType::parse_label`].
///
/// A null cell, empty string, or unknown label is [`RegressionType::None`],
/// and `unrecognized` is true. Discover does not fail on that cell, so an
/// existing file still opens. The caller counts those rows once per run.
#[inline]
pub(super) fn parse_regression_type(s: &str) -> (RegressionType, bool) {
    match RegressionType::parse_label(s) {
        Some(kind) => (kind, false),
        None => (RegressionType::None, true),
    }
}

#[cfg(test)]
#[path = "row_view_tests.rs"]
mod tests;
