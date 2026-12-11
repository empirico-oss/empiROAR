//! Re-aligning a parallel axis onto a partition axis before staging.
//!
//! # The problem this module exists to prevent
//!
//! Every engine in this workspace fans work out over one axis and partitions its
//! output on another. When those two axes are orthogonal, a batch accumulated
//! along the *parallel* axis spans every partition at once, and
//! [`StagingResultsRepository`](crate::StagingResultsRepository) splits it back
//! apart — one file per row.
//!
//! That is not hypothetical. pheno-assoc fans out over predictors and partitions
//! on `(sample_set_id, response_id)`, and the naive version was measured at
//! **82,330 staged files for 82,330 rows, ~580 MB written to produce 8.6 MB**,
//! because a one-row parquet file of that schema is ~7.1 kB of almost pure
//! footer. Causal inference has the identical shape with different axis names: it
//! fans out over exposures and partitions on `outcome_id`, so at K traits the
//! naive version stages one file per *pair*.
//!
//! So the fix lives here rather than in either engine. A worker collects its rows
//! into a [`PartitionRows`] keyed by *partition position within the group*, and
//! the caller merges those per-worker groups into one batch per partition before
//! handing each to `store_batch`. Two engines that each re-derived this would
//! each get one chance to get it wrong.
//!
//! # Why positions and not partition keys
//!
//! Keyed by position rather than by partition value deliberately: the group's
//! partition slice is the index space every collaborator already shares, so a
//! `Vec<Vec<_>>` indexes in one load where a `HashMap<String, _>` would hash and
//! allocate a `String` key per row — at pheno-assoc's production shape, ~838k
//! hashes to recover a grouping the loop already knows positionally.
//!
//! # What the caller still owns
//!
//! Batching policy is here; the barrier is not. This module assumes the caller
//! has a point at which every worker's rows for a group are in hand — a block
//! boundary, a `rayon` join, the end of a write group. Both current callers
//! already have one, which is why accumulating to it is free rather than an added
//! synchronization cost.

/// One worker's rows for a write group, bucketed by partition position.
///
/// Sized to the group's partition count at construction, so pushing is an indexed
/// `Vec` append with no hashing and no per-row key allocation. A partition that
/// produced no rows keeps an empty bucket rather than being absent, which is what
/// lets [`merge_by_partition`] be a straight positional walk.
#[derive(Debug)]
pub struct PartitionRows<T> {
    by_partition: Vec<Vec<T>>,
}

impl<T> PartitionRows<T> {
    /// Empty buckets for a group of `n_partitions` partitions, each pre-sized for
    /// `rows_per_partition` rows.
    ///
    /// Pre-sizing matters on a fit path: without it a worker producing rows for
    /// 512 partitions grows 512 vectors from zero, and the reallocation churn
    /// lands in the middle of the measured loop.
    pub fn with_capacity(n_partitions: usize, rows_per_partition: usize) -> Self {
        Self {
            by_partition: (0..n_partitions)
                .map(|_| Vec::with_capacity(rows_per_partition))
                .collect(),
        }
    }

    /// Record one row against its partition position.
    ///
    /// # Panics
    /// If `partition_position` is outside the partition count this was built for.
    /// The caller enumerates the same slice the count came from, so an
    /// out-of-range position is a caller bug, not a data condition.
    pub fn push(&mut self, partition_position: usize, row: T) {
        self.by_partition[partition_position].push(row);
    }

    /// Append many rows for one partition position, moving them out of `rows`.
    ///
    /// The bulk form of [`Self::push`], for a caller that already has a partition's
    /// rows contiguous — which is the causal runner's shape, since it fits a whole
    /// pair before it has any rows for that pair's outcome.
    ///
    /// # Panics
    /// As [`Self::push`].
    pub fn extend(&mut self, partition_position: usize, rows: &mut Vec<T>) {
        self.by_partition[partition_position].append(rows);
    }

    /// Total rows held across every bucket.
    pub fn len(&self) -> usize {
        self.by_partition.iter().map(Vec::len).sum()
    }

    /// True when no bucket holds a row.
    pub fn is_empty(&self) -> bool {
        self.by_partition.iter().all(Vec::is_empty)
    }
}

/// Merge per-worker groups into one batch per partition, in partition order.
///
/// Yields `(partition_position, rows)` and **skips** partitions with no rows, so a
/// caller never issues an empty `store_batch` (which the repository would treat as
/// a no-op anyway, but which would inflate the call count the staging profile
/// reports).
///
/// Rows are *moved*, not cloned: `Vec::append` drains each worker's bucket into the
/// merged batch. This is the whole point of grouping positionally during the work
/// rather than regrouping afterwards — a post-hoc regroup would either clone every
/// row or need an index sort, and result rows carry heap strings.
pub fn merge_by_partition<T>(
    groups: Vec<PartitionRows<T>>,
    n_partitions: usize,
) -> impl Iterator<Item = (usize, Vec<T>)> {
    // Transpose worker-major into partition-major. Building the whole transpose up
    // front (rather than lazily per partition) keeps `groups` owned by one scope,
    // so the moves below need no interior mutability and no `unsafe`. Built by
    // `collect` rather than `vec![Vec::new(); n]`, which would require `T: Clone`
    // to clone the empty template.
    let mut by_partition: Vec<Vec<T>> = (0..n_partitions).map(|_| Vec::new()).collect();
    for group in groups {
        for (position, mut rows) in group.by_partition.into_iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let merged = &mut by_partition[position];
            if merged.is_empty() {
                // First contributor for this partition: take its buffer whole
                // rather than appending into an empty vec, so the common
                // single-worker-per-partition case does no copying at all.
                *merged = rows;
            } else {
                merged.append(&mut rows);
            }
        }
    }

    by_partition
        .into_iter()
        .enumerate()
        .filter(|(_, rows)| !rows.is_empty())
}

/// Parallel-axis items per write group, given the group shape and a row budget.
///
/// Two-phase staging holds a whole write group's rows in memory before any is
/// written, so `items x partitions` bounds peak footprint. At the shapes both
/// engines document that product is small and this returns the full axis: one
/// group, one barrier, which the caller's loop already has.
///
/// The budget exists for the shape that ignores the guidance. pheno-assoc's
/// `block_size: 2048` on *both* axes is 4.2M rows (~2.3 GB of result rows plus
/// their id strings) — enough to matter next to the ~10 GiB resident peak that
/// engine already runs at. Splitting the parallel axis caps the footprint at the
/// budget while keeping every group's batches partition-aligned, so the file-count
/// win is unaffected: a split group stages `groups x partitions` files instead of
/// `partitions`, still far from one per row.
///
/// Never returns zero, so the caller's chunking always makes progress.
pub fn items_per_write_group(n_items: usize, n_partitions: usize, row_budget: usize) -> usize {
    if n_partitions == 0 || row_budget == 0 {
        return n_items.max(1);
    }
    let budgeted = row_budget / n_partitions;
    budgeted.clamp(1, n_items.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_land_under_their_partition_position() {
        let mut rows: PartitionRows<&str> = PartitionRows::with_capacity(3, 2);
        rows.push(0, "w0p0");
        rows.push(2, "w0p2");
        rows.push(0, "w1p0");
        assert_eq!(rows.len(), 3);
        assert!(!rows.is_empty());

        let merged: Vec<(usize, Vec<&str>)> = merge_by_partition(vec![rows], 3).collect();
        assert_eq!(
            merged,
            vec![(0, vec!["w0p0", "w1p0"]), (2, vec!["w0p2"])],
            "partition 1 produced nothing and must not yield an empty batch"
        );
    }

    /// The bulk form has to land in the same bucket as the scalar one, since a
    /// caller mixing them (rows for one pair, then rows for the next) is the
    /// expected use.
    #[test]
    fn extend_appends_into_the_same_bucket_as_push() {
        let mut rows: PartitionRows<u32> = PartitionRows::with_capacity(2, 1);
        rows.push(0, 1);
        rows.extend(0, &mut vec![2, 3]);
        rows.extend(1, &mut vec![10]);

        let merged: Vec<(usize, Vec<u32>)> = merge_by_partition(vec![rows], 2).collect();
        assert_eq!(merged, vec![(0, vec![1, 2, 3]), (1, vec![10])]);
    }

    /// The merge is the step that makes a batch single-partition. Rows for one
    /// partition spread across workers must arrive in *one* batch, because that
    /// batch count is exactly the staged-file count.
    #[test]
    fn rows_for_one_partition_merge_across_workers_into_a_single_batch() {
        let mut worker_a: PartitionRows<u32> = PartitionRows::with_capacity(2, 1);
        worker_a.push(0, 1);
        worker_a.push(1, 10);
        let mut worker_b: PartitionRows<u32> = PartitionRows::with_capacity(2, 1);
        worker_b.push(0, 2);
        worker_b.push(1, 20);
        let mut worker_c: PartitionRows<u32> = PartitionRows::with_capacity(2, 1);
        worker_c.push(0, 3);

        let merged: Vec<(usize, Vec<u32>)> =
            merge_by_partition(vec![worker_a, worker_b, worker_c], 2).collect();

        assert_eq!(
            merged.len(),
            2,
            "three workers x two partitions must yield two batches, not six"
        );
        assert_eq!(merged[0], (0, vec![1, 2, 3]));
        assert_eq!(merged[1], (1, vec![10, 20]));
    }

    /// Worker order is preserved within a partition, so the row order a
    /// single-threaded run produces is reproducible from the chunk order.
    #[test]
    fn merge_preserves_worker_order_within_a_partition() {
        let mut first: PartitionRows<u32> = PartitionRows::with_capacity(1, 2);
        first.push(0, 1);
        first.push(0, 2);
        let mut second: PartitionRows<u32> = PartitionRows::with_capacity(1, 2);
        second.push(0, 3);

        let merged: Vec<(usize, Vec<u32>)> = merge_by_partition(vec![first, second], 1).collect();
        assert_eq!(merged, vec![(0, vec![1, 2, 3])]);
    }

    /// A group that produced nothing at all must yield no batches, rather than one
    /// empty batch per partition.
    #[test]
    fn all_empty_groups_yield_no_batches() {
        let rows: PartitionRows<u32> = PartitionRows::with_capacity(4, 2);
        assert_eq!(rows.len(), 0);
        assert!(rows.is_empty());
        assert_eq!(merge_by_partition(vec![rows], 4).count(), 0);
    }

    #[test]
    fn a_group_within_budget_is_one_write_group() {
        // pheno-assoc's documented shape: 512 x 512 = 262k rows, well under budget.
        assert_eq!(items_per_write_group(512, 512, 1_000_000), 512);
        // Its measured bench shape is nowhere near it either.
        assert_eq!(items_per_write_group(8_234, 10, 1_000_000), 8_234);
    }

    #[test]
    fn an_oversized_group_splits_to_stay_within_budget() {
        // 2048 x 2048 = 4.2M rows against a 1M budget: 488 items per group.
        let per_group = items_per_write_group(2_048, 2_048, 1_000_000);
        assert_eq!(per_group, 488);
        assert!(
            per_group * 2_048 <= 1_000_000,
            "a group must not exceed the row budget"
        );
        assert_eq!(2_048_usize.div_ceil(per_group), 5, "five write groups");
    }

    /// A partition axis wider than the whole budget still has to make progress:
    /// one item per group is the floor, even though that group exceeds the budget.
    /// Splitting further is impossible without splitting a batch, which would
    /// reintroduce the amplification this exists to prevent.
    #[test]
    fn write_group_size_is_never_zero() {
        assert_eq!(items_per_write_group(100, 10_000_000, 1_000_000), 1);
        assert_eq!(items_per_write_group(0, 10, 1_000_000), 1);
        assert_eq!(items_per_write_group(64, 0, 1_000_000), 64);
        assert_eq!(
            items_per_write_group(64, 10, 0),
            64,
            "a zero budget disables splitting rather than dividing by zero"
        );
    }
}
