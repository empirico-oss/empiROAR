//! Row-group admission by parquet column statistics.
//!
//! A remote parquet read pays for the column chunks of every row group it
//! selects, so the cheapest byte is the one a footer statistic proves cannot
//! match. This module is the one home for that decision, keyed on the two
//! criteria the empiroar result schemas keep a usable statistic for: `position`
//! and `p_value`.
//!
//! # Why this crate
//!
//! Two readers need it and neither can depend on the other: the sumstats GWAS /
//! column-mapped sources (`empiroar_sumstats::parquet_source`, whose Cargo
//! manifest deliberately refuses an `empiroar-gwas` dependency) and conditional
//! locus discovery (`empiroar_gwas::conditional_loci::discovery`). Both already
//! depend on this crate for [`ParquetFileLoader`](crate::genetic_entity_repo::ParquetFileLoader),
//! so homing the helper here adds no dependency to either and creates no cycle.
//!
//! # The safety rule
//!
//! A group is skipped **only** on positive evidence that it cannot match.
//! Absent statistics, an unexpected statistic type, and absent min/max all fall
//! through to "read it" — the cost of reading a group needlessly is time, and
//! the cost of skipping one wrongly is a silently missing variant.

use std::ops::RangeInclusive;

use parquet::file::metadata::RowGroupMetaData;
use parquet::file::statistics::Statistics;

/// Which row groups could contain admitted rows, by their min/max statistics.
///
/// `position_leaf` and `p_value_leaf` are **file** leaf indices (what
/// [`RowGroupMetaData::column`] is indexed by), not indices into the caller's
/// projection: a projected read reorders and drops columns, so resolving a
/// column to its statistics through the projection's own indices would read a
/// different column's min/max and skip groups on the wrong evidence. `None`
/// means this read cannot resolve that column, which disables its criterion
/// rather than skipping anything.
///
/// Passing `None` for both criteria admits every group, so a caller with no
/// filter need not special-case the call.
///
/// # Why only `position` and `p_value`
///
/// These are the two criteria parquet keeps a usable statistic for. A variant-id
/// allowlist is the criterion that narrows a load the most — a few hundred
/// variants out of a million — but there is no row-group statistic for set
/// membership, so it cannot skip anything.
pub fn admitted_row_groups(
    row_groups: &[RowGroupMetaData],
    position_leaf: Option<usize>,
    p_value_leaf: Option<usize>,
    position_window: Option<&RangeInclusive<u32>>,
    max_p_value: Option<f64>,
) -> Vec<usize> {
    (0..row_groups.len())
        .filter(|&index| {
            let group = &row_groups[index];
            if let (Some(window), Some(leaf)) = (position_window, position_leaf) {
                if let Some((min, max)) = u32_bounds(group, leaf) {
                    if excludes_window(&(min..=max), window) {
                        return false;
                    }
                }
            }
            if let (Some(max_p), Some(leaf)) = (max_p_value, p_value_leaf) {
                if let Some(min) = f64_min(group, leaf) {
                    if min > max_p {
                        return false;
                    }
                }
            }
            true
        })
        .collect()
}

/// True when a row group's value range cannot intersect the requested window.
fn excludes_window(group: &RangeInclusive<u32>, window: &RangeInclusive<u32>) -> bool {
    group.end() < window.start() || group.start() > window.end()
}

/// Min/max of a `UInt32` column, which parquet stores as a physical `INT32`.
///
/// A negative bound cannot come from a `UInt32` column and means the statistics
/// disagree with the schema, so it is treated as "no usable bound" rather than
/// wrapped into a huge `u32` — wrapping would produce a bound that excludes
/// every real position.
fn u32_bounds(group: &RowGroupMetaData, leaf: usize) -> Option<(u32, u32)> {
    let statistics = group.column(leaf).statistics()?;
    let Statistics::Int32(values) = statistics else {
        return None;
    };
    let min = u32::try_from(*values.min_opt()?).ok()?;
    let max = u32::try_from(*values.max_opt()?).ok()?;
    Some((min, max))
}

/// Minimum of a `Float64` column. A `NaN` minimum is no bound at all — every
/// comparison against it is false — so it is rejected rather than used.
fn f64_min(group: &RowGroupMetaData, leaf: usize) -> Option<f64> {
    let statistics = group.column(leaf).statistics()?;
    let Statistics::Double(values) = statistics else {
        return None;
    };
    let min = *values.min_opt()?;
    min.is_finite().then_some(min)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use arrow::array::{Float64Array, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use bytes::Bytes;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::arrow::ArrowWriter;
    use parquet::file::metadata::ParquetMetaData;
    use parquet::file::properties::WriterProperties;

    /// Leaf index of `position` in [`two_group_metadata`]'s schema.
    const POSITION_LEAF: usize = 0;
    /// Leaf index of `p_value` in [`two_group_metadata`]'s schema.
    const P_VALUE_LEAF: usize = 1;

    /// A two-row-group file's real metadata, with disjoint statistics per group:
    ///
    /// - group 0: `position` 100..=199, `p_value` minimum `1e-10`
    /// - group 1: `position` 200..=299, `p_value` minimum `0.5`
    ///
    /// Real metadata rather than hand-built `RowGroupMetaData`, because the
    /// statistics types this module matches on (`Statistics::Int32` for a
    /// `UInt32` column, `Statistics::Double` for a `Float64` one) are the
    /// writer's choice, not the reader's, and a hand-built fixture could assert
    /// a pairing parquet never produces.
    fn two_group_metadata() -> Arc<ParquetMetaData> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("position", DataType::UInt32, false),
            Field::new("p_value", DataType::Float64, false),
        ]));
        let rows = 100usize;
        let batch = |first_position: u32, p_min: f64| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(UInt32Array::from(
                        (0..rows)
                            .map(|i| first_position + i as u32)
                            .collect::<Vec<_>>(),
                    )),
                    Arc::new(Float64Array::from(
                        (0..rows)
                            .map(|i| if i == 0 { p_min } else { 0.9 })
                            .collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("fixture batch")
        };
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rows))
            .build();
        let mut buffer: Vec<u8> = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buffer, Arc::clone(&schema), Some(props))
            .expect("arrow writer");
        writer.write(&batch(100, 1e-10)).expect("write group 0");
        writer.write(&batch(200, 0.5)).expect("write group 1");
        writer.close().expect("close writer");

        let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(buffer))
            .expect("read fixture footer");
        let metadata = Arc::clone(builder.metadata());
        assert_eq!(metadata.num_row_groups(), 2, "fixture must have two groups");
        metadata
    }

    #[test]
    fn no_criteria_admits_every_group() {
        // A caller with neither a window nor a threshold must get every index
        // back, so "no filter" needs no special case at the call site. Asserted
        // over a file whose statistics WOULD exclude a group if either criterion
        // were consulted, so the "admits everything" claim is not vacuous.
        let metadata = two_group_metadata();
        assert_eq!(
            admitted_row_groups(
                metadata.row_groups(),
                Some(POSITION_LEAF),
                Some(P_VALUE_LEAF),
                None,
                None
            ),
            vec![0, 1]
        );
        // An empty file has no group to admit.
        assert_eq!(
            admitted_row_groups(&[], None, None, None, None),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn each_criterion_skips_only_the_group_its_statistics_rule_out() {
        let metadata = two_group_metadata();
        let groups = metadata.row_groups();
        let admitted = |window: Option<&RangeInclusive<u32>>, max_p: Option<f64>| {
            admitted_row_groups(
                groups,
                Some(POSITION_LEAF),
                Some(P_VALUE_LEAF),
                window,
                max_p,
            )
        };

        // Only group 0's p_value minimum is below a genome-wide threshold.
        assert_eq!(admitted(None, Some(5e-8)), vec![0]);
        // Only group 1 covers this position window.
        assert_eq!(admitted(Some(&(250u32..=260)), None), vec![1]);
        // Both criteria: group 0 is ruled out by position, group 1 by p_value.
        assert!(admitted(Some(&(250u32..=260)), Some(5e-8)).is_empty());
        // Criteria that no group's statistics contradict admit both.
        assert_eq!(admitted(Some(&(150u32..=250)), Some(1.0)), vec![0, 1]);
    }

    #[test]
    fn an_unresolved_leaf_disables_its_criterion_rather_than_skipping() {
        // The safety rule: a criterion this read cannot resolve to a leaf must
        // not skip anything, or a projection change would silently drop rows.
        let metadata = two_group_metadata();
        let groups = metadata.row_groups();
        assert_eq!(
            admitted_row_groups(groups, None, None, Some(&(250u32..=260)), Some(5e-8)),
            vec![0, 1],
            "neither criterion can be applied without a leaf index"
        );
        // Resolving only p_value still applies only p_value.
        assert_eq!(
            admitted_row_groups(
                groups,
                None,
                Some(P_VALUE_LEAF),
                Some(&(1u32..=2)),
                Some(5e-8)
            ),
            vec![0]
        );
    }

    #[test]
    fn excludes_window_only_on_disjoint_ranges() {
        let window = 100u32..=200;
        assert!(excludes_window(&(1..=99), &window));
        assert!(excludes_window(&(201..=300), &window));
        // Touching at either edge is an overlap, not an exclusion.
        assert!(!excludes_window(&(1..=100), &window));
        assert!(!excludes_window(&(200..=300), &window));
        assert!(!excludes_window(&(120..=130), &window));
    }
}
