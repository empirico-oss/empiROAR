//! Scan and load batch decoding for the GWAS parquet source.
//!
//! A scan batch becomes [`VariantPValue`] rows. A load batch becomes canonical
//! [`SumstatRow`]s: alleles from the allele columns or a CPRA id, a positive
//! finite standard error read or derived from the contingency cells, and `f64`
//! widened at decode. Column coercion is here because decode is the only caller
//! that needs a typed array.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Float32Array, Float64Array, StringArray, UInt32Array};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use log::debug;

use empiroar_core::contingency::log_or_se;

use crate::alleles::{Allele, AllelePair};
use crate::columns::gwas;
use crate::error::SumstatError;
use crate::row::{EffectOrientation, SumstatRow, TestType, VariantPValue};
use crate::source::VariantFilter;

/// Why rows were dropped at read time, for one `load` call.
///
/// The source is the only layer that can explain an unusable row —
/// [`SumstatSource::load`] guarantees every row it returns is weightable, so a
/// dropped row leaves no trace anywhere else. Counting by cause and logging the
/// tally is what keeps "this trait yielded no instruments" diagnosable.
#[derive(Debug, Default)]
pub(super) struct DropTally {
    /// A null `genetic_entity_id` or `position`, or a null `p_value`.
    ///
    /// Counted apart from [`DropTally::no_effect`] because they mean different
    /// things: a null `beta` is an association the writer could not estimate.
    /// A null identity column is a file disagreeing with its schema. A null
    /// `p_value` is a null headline when the kind describes the terminal
    /// test, or the headline was non-finite. A set kind on its own does not
    /// null the headline. That row is not an instrument, so it is dropped
    /// here rather than parsed.
    malformed_row: usize,
    /// Neither the allele columns nor a CPRA id yielded a pair.
    no_alleles: usize,
    /// First variant id dropped because the file has no allele columns and the
    /// id is not CPRA. Set only on that path, so a load that kept nothing can
    /// name the missing columns instead of returning an empty vec.
    pub(super) unrecoverable_id: Option<String>,
    no_effect: usize,
    no_standard_error: usize,
    filtered: usize,
}

impl DropTally {
    pub(super) fn log(&self, trait_id: &str) {
        let total = self.malformed_row
            + self.no_alleles
            + self.no_effect
            + self.no_standard_error
            + self.filtered;
        if total == 0 {
            return;
        }
        debug!(
            "{trait_id}: dropped {total} rows at read time ({} null identity or p_value, \
             {} with no alleles in effect_allele/other_allele or a CPRA id, \
             {} null or non-finite effect, {} no usable standard error, {} filtered out)",
            self.malformed_row,
            self.no_alleles,
            self.no_effect,
            self.no_standard_error,
            self.filtered
        );
    }
}

/// Decode one batch of the three-column scan projection.
///
/// Unlike [`decode_load_batch`] this never parses the variant id, so an
/// RSID-keyed input scans fine and only fails when a load actually needs its
/// alleles. Discovery is a p-value question; alleles are a harmonization
/// question.
pub(super) fn decode_scan_batch(
    batch: &RecordBatch,
    chrom: &Arc<str>,
    filter: &VariantFilter,
    out: &mut Vec<VariantPValue>,
) -> Result<(), SumstatError> {
    let ids = utf8_column(batch, gwas::GENETIC_ENTITY_ID)?;
    let ids = downcast_utf8(&ids, gwas::GENETIC_ENTITY_ID)?;
    let positions = u32_column(batch, gwas::POSITION)?;
    let positions = downcast_u32(&positions, gwas::POSITION)?;
    let p_values = f64_column(batch, gwas::P_VALUE)?;
    let p_values = downcast_f64(&p_values, gwas::P_VALUE)?;

    for row in 0..batch.num_rows() {
        if ids.is_null(row) || positions.is_null(row) || p_values.is_null(row) {
            continue;
        }
        let variant_id = ids.value(row);
        let position = positions.value(row);
        let p_value = p_values.value(row);
        if !filter.admits(variant_id, chrom, position, p_value) {
            continue;
        }
        out.push(VariantPValue {
            variant_id: Arc::from(variant_id),
            chrom: chrom.clone(),
            position,
            p_value,
            // GWAS discovery is a p-value question and does not project an effect.
            effect_size: None,
        });
    }
    Ok(())
}

/// Decode one batch of the full load projection into canonical rows.
///
/// Every `continue` here is a row the caller will never see, which is why each
/// one is counted: see [`DropTally`].
pub(super) fn decode_load_batch(
    batch: &RecordBatch,
    chrom: &Arc<str>,
    filter: &VariantFilter,
    out: &mut Vec<SumstatRow>,
    dropped: &mut DropTally,
) -> Result<(), SumstatError> {
    let ids = utf8_column(batch, gwas::GENETIC_ENTITY_ID)?;
    let ids = downcast_utf8(&ids, gwas::GENETIC_ENTITY_ID)?;
    let regression_types = utf8_column(batch, gwas::REGRESSION_TYPE)?;
    let regression_types = downcast_utf8(&regression_types, gwas::REGRESSION_TYPE)?;

    let positions = u32_column(batch, gwas::POSITION)?;
    let positions = downcast_u32(&positions, gwas::POSITION)?;
    let p_values = f64_column(batch, gwas::P_VALUE)?;
    let p_values = downcast_f64(&p_values, gwas::P_VALUE)?;
    let betas = f32_column(batch, gwas::BETA)?;
    let betas = downcast_f32(&betas, gwas::BETA)?;
    let standard_errors = f32_column(batch, gwas::STANDARD_ERROR)?;
    let standard_errors = downcast_f32(&standard_errors, gwas::STANDARD_ERROR)?;

    // The count columns, all `UInt32`. Held as owned arrays so the downcasts
    // below borrow from something that outlives the row loop.
    let counts = CountColumns::decode(batch)?;
    let alleles = AlleleColumns::decode(batch)?;

    for row in 0..batch.num_rows() {
        if ids.is_null(row) || positions.is_null(row) || p_values.is_null(row) {
            dropped.malformed_row += 1;
            continue;
        }
        let variant_id = ids.value(row);
        let position = positions.value(row);
        let p_value = p_values.value(row);

        // Resolved before the filter. An id-filtered load of an RSID file with
        // no allele columns must still name those columns when it keeps nothing;
        // filtering first would report the same file as an empty result.
        let pair = alleles
            .as_ref()
            .and_then(|columns| columns.alleles(row))
            .or_else(|| cpra_alleles(variant_id));
        if pair.is_none() && alleles.is_none() && dropped.unrecoverable_id.is_none() {
            dropped.unrecoverable_id = Some(variant_id.to_string());
        }

        if !filter.admits(variant_id, chrom, position, p_value) {
            dropped.filtered += 1;
            continue;
        }

        // Columns win when both cells are present. A null cell, or a file that
        // never had the columns, falls back to the id.
        let Some(pair) = pair else {
            dropped.no_alleles += 1;
            continue;
        };

        let Some(beta) = finite_f32(betas, row) else {
            dropped.no_effect += 1;
            continue;
        };

        let test_type = TestType::parse(regression_types.value_or_empty(row));
        let Some(se) = resolve_standard_error(standard_errors, row, test_type, &counts) else {
            dropped.no_standard_error += 1;
            continue;
        };

        let row_out = SumstatRow {
            variant_id: Arc::from(variant_id),
            chrom: chrom.clone(),
            position,
            alleles: pair,
            // Both sources are ALT-oriented. The columns exist only on an "alt"
            // run, and the id path takes effect from the parsed ALT field.
            effect_orientation: Some(EffectOrientation::Alt),
            beta,
            se,
            p_value,
            eaf: counts.effect_allele_frequency(row),
            n_samples: counts.n_samples(row),
            n_cases: counts.n_cases(row),
            n_controls: counts.n_controls(row),
            test_type,
        };

        // The contract, enforced rather than assumed: a row that reaches a caller
        // is weightable. The checks above establish it, so this is the assertion
        // that they stay sufficient as the decode grows.
        if !row_out.is_weightable() {
            dropped.no_standard_error += 1;
            continue;
        }
        out.push(row_out);
    }
    Ok(())
}

/// A finite `f32` at `row`, widened. `None` for null or non-finite.
fn finite_f32(column: &Float32Array, row: usize) -> Option<f64> {
    if column.is_null(row) {
        return None;
    }
    let value = column.value(row) as f64;
    value.is_finite().then_some(value)
}

/// The row's standard error: read when usable, back-calculated when it must be.
///
/// Fisher's-exact rows carry `beta = ln(OR)` and a **null** `standard_error` by
/// construction, so without the log-odds-ratio SE from the 2x2 cells every
/// Fisher-tested variant would be dropped as unweightable, silently costing a
/// binary trait all of its instruments. The formula lives in `empiroar-core`;
/// see [`log_or_se`]. Meta-analysis does not use it: a Fisher's exact row with
/// no stored standard error is pooled from its own chi-square or p-value.
fn resolve_standard_error(
    column: &Float32Array,
    row: usize,
    test_type: TestType,
    counts: &CountColumns,
) -> Option<f64> {
    if let Some(se) = finite_f32(column, row) {
        if se > 0.0 {
            return se.into();
        }
    }
    if !test_type.se_is_derived_from_contingency() {
        return None;
    }
    let (alt_cases, alt_controls, ref_cases, ref_controls) = counts.contingency(row);
    log_or_se(alt_cases, alt_controls, ref_cases, ref_controls).filter(|se| *se > 0.0)
}

/// The eleven `UInt32` count columns of the load projection, decoded once per
/// batch.
///
/// Grouped rather than passed as eleven parallel locals for the reason
/// `ExposureAssociations` gives on the estimator side: same-typed arrays in a row
/// are silently transposable, and here the transposition would swap case and
/// control counts — which flips the sign of a cell-derived odds ratio's
/// asymmetry without changing a single shape.
struct CountColumns {
    n_samples: UInt32Array,
    n_cases: UInt32Array,
    n_controls: UInt32Array,
    n_alt_alleles: UInt32Array,
    n_ref_alleles: UInt32Array,
    n_alt_cases: UInt32Array,
    n_alt_controls: UInt32Array,
    n_ref_cases: UInt32Array,
    n_ref_controls: UInt32Array,
}

impl CountColumns {
    fn decode(batch: &RecordBatch) -> Result<Self, SumstatError> {
        // Each column is cast to an owned array and then cloned out of the
        // downcast, because the alternative — holding the `ArrayRef`s and
        // downcasting per access — would borrow from locals this constructor
        // drops. A `UInt32Array` clone is a shared-buffer clone, not a copy.
        fn column(batch: &RecordBatch, name: &'static str) -> Result<UInt32Array, SumstatError> {
            let array = u32_column(batch, name)?;
            Ok(downcast_u32(&array, name)?.clone())
        }
        Ok(CountColumns {
            n_samples: column(batch, gwas::N_SAMPLES)?,
            n_cases: column(batch, gwas::N_CASES)?,
            n_controls: column(batch, gwas::N_CONTROLS)?,
            n_alt_alleles: column(batch, gwas::N_ALT_ALLELES)?,
            n_ref_alleles: column(batch, gwas::N_REF_ALLELES)?,
            n_alt_cases: column(batch, gwas::N_ALT_CASES)?,
            n_alt_controls: column(batch, gwas::N_ALT_CONTROLS)?,
            n_ref_cases: column(batch, gwas::N_REF_CASES)?,
            n_ref_controls: column(batch, gwas::N_REF_CONTROLS)?,
        })
    }

    fn n_samples(&self, row: usize) -> u32 {
        value_or_zero(&self.n_samples, row)
    }

    /// `None` rather than `Some(0)` for a zero count: zero cases does not mean
    /// "a binary trait with no cases", it means the trait is not binary, and
    /// `Option` is how [`SumstatRow`] says so. A `Some(0)` would let a downstream
    /// consumer compute a case fraction of 0 for a quantitative trait.
    fn n_cases(&self, row: usize) -> Option<u32> {
        Some(value_or_zero(&self.n_cases, row)).filter(|n| *n > 0)
    }

    fn n_controls(&self, row: usize) -> Option<u32> {
        Some(value_or_zero(&self.n_controls, row)).filter(|n| *n > 0)
    }

    /// The 2x2 cells in [`log_or_se`]'s argument order.
    ///
    /// Returned as a tuple from one place so the four counts cannot be reordered
    /// at the call site — the ordering mistake this function exists to prevent.
    fn contingency(&self, row: usize) -> (u32, u32, u32, u32) {
        (
            value_or_zero(&self.n_alt_cases, row),
            value_or_zero(&self.n_alt_controls, row),
            value_or_zero(&self.n_ref_cases, row),
            value_or_zero(&self.n_ref_controls, row),
        )
    }

    /// Effect-allele frequency, where derivable.
    ///
    /// Derived from the allele counts already projected, not from the `aaf`
    /// column: the counts are exact, and a reader that preferred `aaf` would
    /// narrow them to `f32`. The effect allele is ALT, so this is
    /// `alt / (alt + ref)` through [`empiroar_core::contingency::allele_frequency`].
    ///
    /// `None` when the denominator is zero, which is a variant no sample carried
    /// a call for: a frequency of `0/0` is not 0, it is unknown.
    fn effect_allele_frequency(&self, row: usize) -> Option<f64> {
        empiroar_core::contingency::allele_frequency(
            value_or_zero(&self.n_alt_alleles, row),
            value_or_zero(&self.n_ref_alleles, row),
        )
    }
}

/// The two allele columns, decoded once per batch when the file has both.
///
/// `None` from [`AlleleColumns::decode`] means the file has neither or only
/// one, which is the CPRA fallback for the whole batch. A present pair with a
/// null cell is a per-row fallback, decided by [`AlleleColumns::alleles`].
struct AlleleColumns {
    effect: StringArray,
    other: StringArray,
}

impl AlleleColumns {
    fn decode(batch: &RecordBatch) -> Result<Option<Self>, SumstatError> {
        if batch.column_by_name(gwas::EFFECT_ALLELE).is_none()
            || batch.column_by_name(gwas::OTHER_ALLELE).is_none()
        {
            return Ok(None);
        }
        fn column(batch: &RecordBatch, name: &'static str) -> Result<StringArray, SumstatError> {
            let array = utf8_column(batch, name)?;
            Ok(downcast_utf8(&array, name)?.clone())
        }
        Ok(Some(AlleleColumns {
            effect: column(batch, gwas::EFFECT_ALLELE)?,
            other: column(batch, gwas::OTHER_ALLELE)?,
        }))
    }

    /// The row's pair, or `None` when either cell is null or empty.
    ///
    /// Empty is treated as absent: a blank allele is not an allele, and falling
    /// through to the id is the same recovery a null cell gets.
    fn alleles(&self, row: usize) -> Option<AllelePair> {
        let effect = non_empty(&self.effect, row)?;
        let other = non_empty(&self.other, row)?;
        Some(AllelePair::new(Allele::new(effect), Allele::new(other)))
    }
}

fn non_empty(column: &StringArray, row: usize) -> Option<&str> {
    if column.is_null(row) {
        return None;
    }
    let value = column.value(row);
    (!value.is_empty()).then_some(value)
}

/// Effect = ALT, other = REF, from a `chr:pos:ref:alt` id.
///
/// `None` for an RSID or any other non-CPRA label. This is the fallback for a
/// file that has no allele columns, or a row whose allele cells are null.
fn cpra_alleles(variant_id: &str) -> Option<AllelePair> {
    let parsed = empiroar_core::variant_id::parse(variant_id)?;
    Some(AllelePair::new(
        Allele::new(&parsed.alt_allele),
        Allele::new(&parsed.ref_allele),
    ))
}

fn value_or_zero(column: &UInt32Array, row: usize) -> u32 {
    if column.is_null(row) {
        0
    } else {
        column.value(row)
    }
}

/// Extension so a null string reads as empty rather than panicking, matching
/// [`TestType::parse`]'s documented handling of an absent label.
trait Utf8Access {
    fn value_or_empty(&self, row: usize) -> &str;
}

impl Utf8Access for StringArray {
    fn value_or_empty(&self, row: usize) -> &str {
        if self.is_null(row) {
            ""
        } else {
            self.value(row)
        }
    }
}

/// Coerce a column to `target`, without copying when it already matches.
///
/// `regression_type` is dictionary-encoded in real GWAS output (the writer
/// dictionary-encodes its low-cardinality string columns), so a reader that
/// downcast straight to `StringArray` would fail on production files while
/// passing on hand-written test fixtures. Casting covers both. Returning the
/// `ArrayRef` unchanged when the type already matches keeps the common case free:
/// `ArrayRef` is an `Arc`, so that clone shares the buffer.
fn coerced(batch: &RecordBatch, name: &str, target: &DataType) -> Result<ArrayRef, SumstatError> {
    let column = batch
        .column_by_name(name)
        .ok_or_else(|| SumstatError::MissingColumns {
            path: "record batch".to_string(),
            missing: vec![name.to_string()],
        })?;
    if column.data_type() == target {
        return Ok(Arc::clone(column));
    }
    cast(column, target).map_err(|e| SumstatError::UnexpectedColumnType {
        column: name.to_string(),
        expected: format!("{target:?}"),
        actual: format!("{:?} ({e})", column.data_type()),
    })
}

pub(crate) fn utf8_column(batch: &RecordBatch, name: &str) -> Result<ArrayRef, SumstatError> {
    coerced(batch, name, &DataType::Utf8)
}

pub(crate) fn u32_column(batch: &RecordBatch, name: &str) -> Result<ArrayRef, SumstatError> {
    coerced(batch, name, &DataType::UInt32)
}

pub(super) fn f32_column(
    batch: &RecordBatch,
    name: &'static str,
) -> Result<ArrayRef, SumstatError> {
    coerced(batch, name, &DataType::Float32)
}

pub(crate) fn f64_column(batch: &RecordBatch, name: &str) -> Result<ArrayRef, SumstatError> {
    coerced(batch, name, &DataType::Float64)
}

/// The downcasts, one per Arrow type. Each reports the column name, because
/// "downcast failed" without it is unactionable in a sixteen-column projection.
macro_rules! downcast_fn {
    ($name:ident, $array:ty, $label:literal) => {
        pub(crate) fn $name<'a>(
            array: &'a ArrayRef,
            column: &str,
        ) -> Result<&'a $array, SumstatError> {
            array.as_any().downcast_ref::<$array>().ok_or_else(|| {
                SumstatError::UnexpectedColumnType {
                    column: column.to_string(),
                    expected: $label.to_string(),
                    actual: format!("{:?}", array.data_type()),
                }
            })
        }
    };
}

downcast_fn!(downcast_utf8, StringArray, "Utf8");
downcast_fn!(downcast_u32, UInt32Array, "UInt32");
downcast_fn!(downcast_f32, Float32Array, "Float32");
downcast_fn!(downcast_f64, Float64Array, "Float64");

#[cfg(test)]
mod tests {
    use super::*;

    use approx::assert_abs_diff_eq;

    use tempfile::TempDir;

    use crate::alleles::Allele;
    use crate::parquet_source::open::tests::{source, tree, write_leaf, FixtureRow};
    use crate::row::EffectOrientation;
    use crate::source::{SumstatSource, VariantFilter};

    use std::sync::Arc;

    use arrow::datatypes::{Field, Schema};
    use arrow::record_batch::RecordBatch;

    /// The whole row, canonicalized. Alleles come from the id (effect = ALT), the
    /// chromosome from the path, and the frequency from the allele counts — none
    /// of which are columns the reader could have projected.
    #[test]
    fn load_canonicalizes_a_row_from_the_id_the_path_and_the_counts() {
        let dir = tree(&[FixtureRow::quantitative("1:100:A:G", 100)]);
        let rows = source(&dir)
            .load(&VariantFilter::all())
            .expect("load succeeds");

        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(&*row.variant_id, "1:100:A:G");
        // From the Hive path, not the file body.
        assert_eq!(&*row.chrom, "1");
        assert_eq!(row.position, 100);
        // Effect allele is ALT, other is REF: GWAS `beta` is per alt allele.
        assert_eq!(row.alleles.effect(), &Allele::new("G"));
        assert_eq!(row.alleles.other(), &Allele::new("A"));
        assert_eq!(row.effect_orientation, Some(EffectOrientation::Alt));
        assert_abs_diff_eq!(row.beta, 0.25, epsilon = 1e-6);
        assert_abs_diff_eq!(row.se, 0.05, epsilon = 1e-6);
        // 3000 alt / 10000 total.
        assert_abs_diff_eq!(row.eaf.expect("eaf"), 0.3, epsilon = 1e-9);
        assert_eq!(row.n_samples, 10_000);
        assert_eq!(row.test_type, TestType::LinearRegression);
        assert!(row.is_weightable());
    }

    /// A quantitative trait has no cases, and that must read as "not binary"
    /// rather than "a binary trait with zero cases" — otherwise a consumer
    /// computes a case fraction of 0 for a continuous phenotype.
    #[test]
    fn zero_case_counts_read_as_absent_rather_than_zero() {
        let dir = tree(&[FixtureRow::quantitative("1:100:A:G", 100)]);
        let rows = source(&dir).load(&VariantFilter::all()).expect("load");
        assert_eq!(rows[0].n_cases, None);
        assert_eq!(rows[0].n_controls, None);
    }

    /// The scan projection returns three columns and never parses the id, so an
    /// RSID-keyed input scans fine. Discovery is a p-value question; alleles are a
    /// harmonization question.
    #[test]
    fn scan_returns_loci_and_p_values_without_parsing_the_id() {
        let dir = tree(&[
            FixtureRow::quantitative("rs12345", 100),
            FixtureRow::quantitative("1:200:C:T", 200),
        ]);
        let scanned = source(&dir)
            .scan(&VariantFilter::all())
            .expect("scan succeeds");

        assert_eq!(scanned.len(), 2);
        assert_eq!(&*scanned[0].variant_id, "rs12345");
        assert_eq!(&*scanned[0].chrom, "1");
        assert_eq!(scanned[0].position, 100);
        assert_abs_diff_eq!(scanned[0].p_value, 1e-10, epsilon = 1e-20);
    }

    /// A load, unlike a scan, needs alleles. On a file without the allele
    /// columns they exist only inside the id, so an RSID row is dropped while
    /// its CPRA neighbours survive. This is the CPRA-fallback acceptance.
    #[test]
    fn load_drops_a_non_cpra_id_and_keeps_the_rest_on_a_file_without_allele_columns() {
        let dir = tree(&[
            FixtureRow::quantitative("rs12345", 100),
            FixtureRow::quantitative("1:200:C:T", 200),
        ]);
        let rows = source(&dir).load(&VariantFilter::all()).expect("load");
        assert_eq!(rows.len(), 1);
        assert_eq!(&*rows[0].variant_id, "1:200:C:T");
        assert_eq!(rows[0].effect_orientation, Some(EffectOrientation::Alt));
    }

    /// An RSID-only file with no allele columns has nowhere to read alleles
    /// from. The load fails, and the message names the columns that would have
    /// supplied them — a silent drop would look like a threshold
    /// miss.
    #[test]
    fn load_of_an_rsid_only_file_without_allele_columns_names_them() {
        let dir = tree(&[
            FixtureRow::quantitative("rs12345", 100),
            FixtureRow::quantitative("rs67890", 200),
        ]);
        let err = source(&dir)
            .load(&VariantFilter::all())
            .expect_err("an RSID-only file without allele columns cannot be loaded");
        let rendered = err.to_string();
        assert!(rendered.contains("rs12345"), "{rendered}");
        assert!(rendered.contains("effect_allele"), "{rendered}");
        assert!(rendered.contains("other_allele"), "{rendered}");
    }

    /// An id filter does not hide the gap. The requested RSID is still an RSID
    /// on a file with no allele columns, so the load names them.
    #[test]
    fn a_filtered_rsid_load_without_allele_columns_names_them() {
        let dir = tree(&[
            FixtureRow::quantitative("rs12345", 100),
            FixtureRow::quantitative("1:200:C:T", 200),
        ]);
        let err = source(&dir)
            .load(&VariantFilter::all().with_ids(["rs12345"]))
            .expect_err("the requested id has no alleles to recover");
        let rendered = err.to_string();
        assert!(rendered.contains("rs12345"), "{rendered}");
        assert!(rendered.contains("effect_allele"), "{rendered}");
        assert!(rendered.contains("other_allele"), "{rendered}");
    }

    /// When the allele columns are present an RSID is a join key, not a parse
    /// failure. The effect allele is the column, not something recovered from
    /// the id.
    #[test]
    fn load_takes_alleles_from_the_allele_columns_for_an_rsid_row() {
        let dir =
            tree(&[FixtureRow::quantitative("rs12345", 100).with_alleles(Some("G"), Some("A"))]);
        let rows = source(&dir)
            .load(&VariantFilter::all())
            .expect("load succeeds");

        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(&*row.variant_id, "rs12345");
        assert_eq!(row.alleles.effect(), &Allele::new("G"));
        assert_eq!(row.alleles.other(), &Allele::new("A"));
        assert_eq!(row.effect_orientation, Some(EffectOrientation::Alt));
    }

    /// A null allele cell is not an allele. The id still is, so the row survives
    /// on the CPRA fallback rather than being dropped for a null column.
    #[test]
    fn load_falls_back_to_the_id_when_allele_columns_are_null() {
        let dir = tree(&[
            FixtureRow::quantitative("1:100:A:G", 100).with_alleles(None, None),
            FixtureRow::quantitative("rs999", 200).with_alleles(None, Some("A")),
        ]);
        let rows = source(&dir).load(&VariantFilter::all()).expect("load");

        assert_eq!(rows.len(), 1);
        assert_eq!(&*rows[0].variant_id, "1:100:A:G");
        assert_eq!(rows[0].alleles.effect(), &Allele::new("G"));
        assert_eq!(rows[0].alleles.other(), &Allele::new("A"));
        assert_eq!(rows[0].effect_orientation, Some(EffectOrientation::Alt));
    }

    /// Projecting the allele columns must not shift the position leaf the
    /// pruner reads. A wrong leaf skips groups on the wrong statistic and loses
    /// instruments with no error.
    #[test]
    fn row_group_pruning_is_unchanged_when_allele_columns_are_projected() {
        let rows: Vec<FixtureRow> = (0..20)
            .map(|i| {
                FixtureRow::quantitative("1:0:A:G", 100 + i * 10).with_alleles(Some("G"), Some("A"))
            })
            .collect();
        let dir = TempDir::new().expect("temp dir");
        write_leaf(dir.path(), "all", "bmi", "1", "part-0", &rows, 5);
        let source = source(&dir);

        let all = source.load(&VariantFilter::all()).expect("load");
        assert_eq!(all.len(), 20);
        assert!(all
            .iter()
            .all(|row| row.alleles.effect() == &Allele::new("G")));

        for window in [100..=140, 140..=160, 145..=155, 0..=99, 291..=400] {
            let pruned = source
                .load(&VariantFilter::all().with_position_range(window.clone()))
                .expect("windowed load");
            let expected: Vec<u32> = all
                .iter()
                .filter(|row| window.contains(&row.position))
                .map(|row| row.position)
                .collect();
            let got: Vec<u32> = pruned.iter().map(|row| row.position).collect();
            assert_eq!(got, expected, "window {window:?}");
        }
    }

    /// Fisher's exact carries `beta = ln(OR)` and a **null** standard error by
    /// construction. Without the log-odds-ratio SE from the 2x2 cells every
    /// Fisher-tested variant would be dropped as unweightable, silently costing
    /// a binary trait all of its instruments.
    #[test]
    fn a_fisher_exact_row_gets_its_standard_error_from_the_contingency_table() {
        let mut row = FixtureRow::quantitative("1:100:A:G", 100);
        row.regression_type = "FisherExact";
        row.standard_error = None;
        row.n_cases = 40;
        row.n_controls = 60;
        row.n_alt_cases = 10;
        row.n_alt_controls = 20;
        row.n_ref_cases = 30;
        row.n_ref_controls = 40;

        let dir = tree(&[row]);
        let rows = source(&dir).load(&VariantFilter::all()).expect("load");

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].test_type, TestType::FisherExact);
        let expected = log_or_se(10, 20, 30, 40).expect("finite");
        assert_abs_diff_eq!(rows[0].se, expected, epsilon = 1e-12);
        assert_eq!(rows[0].n_cases, Some(40));
    }

    /// A null headline is not an instrument, even when beta and SE are finite.
    /// A null `genetic_entity_id` is also dropped. The finite neighbour is kept.
    #[test]
    fn load_and_scan_drop_a_null_headline_and_a_null_id() {
        let mut null_headline = FixtureRow::quantitative("1:100:A:G", 100);
        null_headline.p_value = None;
        let finite = FixtureRow::quantitative("1:200:C:T", 200);
        let mut null_id = FixtureRow::quantitative("1:300:G:A", 300);
        null_id.variant_id = None;

        let dir = tree(&[null_headline, finite, null_id]);
        let loaded = source(&dir).load(&VariantFilter::all()).expect("load");
        assert_eq!(loaded.len(), 1);
        assert_eq!(&*loaded[0].variant_id, "1:200:C:T");
        assert_eq!(loaded[0].position, 200);

        let scanned = source(&dir).scan(&VariantFilter::all()).expect("scan");
        assert_eq!(scanned.len(), 1);
        assert_eq!(&*scanned[0].variant_id, "1:200:C:T");
        assert_eq!(scanned[0].position, 200);
    }

    /// A null standard error on a test that has no contingency fallback is a row
    /// no estimator can weight, so it is dropped rather than surfaced.
    #[test]
    fn a_linear_row_with_no_standard_error_is_dropped() {
        let mut row = FixtureRow::quantitative("1:100:A:G", 100);
        row.standard_error = None;
        let dir = tree(&[row]);
        assert!(source(&dir)
            .load(&VariantFilter::all())
            .expect("load")
            .is_empty());
    }

    /// Every shape of unweightable row is dropped at read time, because
    /// `SumstatSource::load` guarantees its callers weightable rows.
    #[test]
    fn null_zero_and_non_finite_statistics_are_all_dropped() {
        let cases: Vec<(&str, Option<f32>, Option<f32>)> = vec![
            ("null beta", None, Some(0.05)),
            ("zero se", Some(0.25), Some(0.0)),
            ("non-finite se", Some(0.25), Some(f32::INFINITY)),
            ("non-finite beta", Some(f32::NAN), Some(0.05)),
        ];
        for (label, beta, standard_error) in cases {
            let mut row = FixtureRow::quantitative("1:100:A:G", 100);
            row.beta = beta;
            row.standard_error = standard_error;
            let dir = tree(&[row]);
            assert!(
                source(&dir)
                    .load(&VariantFilter::all())
                    .expect("load")
                    .is_empty(),
                "{label} must be dropped"
            );
        }
    }

    /// A variant no sample carried a call for has an unknown frequency, not a
    /// frequency of zero — `0/0` is not `0`.
    #[test]
    fn a_zero_allele_count_denominator_yields_no_frequency() {
        let mut row = FixtureRow::quantitative("1:100:A:G", 100);
        row.n_alt_alleles = 0;
        row.n_ref_alleles = 0;
        let dir = tree(&[row]);
        let rows = source(&dir).load(&VariantFilter::all()).expect("load");
        assert_eq!(rows[0].eaf, None);
    }

    /// The reader must survive a dictionary-encoded `regression_type`, which is
    /// what the real writer emits for its low-cardinality string columns. A
    /// reader that downcast straight to `StringArray` passes on a hand-written
    /// fixture and fails on production output, so the coercion is pinned here.
    #[test]
    fn a_dictionary_encoded_string_column_is_coerced() {
        use arrow::array::DictionaryArray;
        use arrow::datatypes::Int32Type;

        let dictionary: DictionaryArray<Int32Type> = vec!["LinearRegression", "FisherExact"]
            .into_iter()
            .collect();
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                gwas::REGRESSION_TYPE,
                dictionary.data_type().clone(),
                false,
            )])),
            vec![Arc::new(dictionary)],
        )
        .expect("dictionary batch");

        let coerced = utf8_column(&batch, gwas::REGRESSION_TYPE).expect("coerces to Utf8");
        let strings = downcast_utf8(&coerced, gwas::REGRESSION_TYPE).expect("downcasts");
        assert_eq!(strings.value(0), "LinearRegression");
        assert_eq!(strings.value(1), "FisherExact");
    }
}
