//! Partition-key grouping for one staged batch.
//!
//! Confirms a single-partition batch without allocating a key per row, then
//! falls through to a full key build only when the batch spans partitions.

use std::collections::HashMap;
use std::error::Error;

use crate::partition_config::PartitionConfig;
use crate::record::ArrowResultRecord;

/// Whether two records route to the same partition, without building either
/// one's key.
///
/// Compares the configured columns' values pairwise as `Option<&str>`, so this
/// allocates nothing — where [`PartitionConfig::extract_partition_key`] costs
/// one `format!` per column plus a `join`. Two records that both *lack* a
/// configured value compare equal; that is not a claim they are routable, and
/// the caller still builds a key (and so still errors) before using the group.
fn same_partition<T: ArrowResultRecord>(partition_config: &PartitionConfig, a: &T, b: &T) -> bool {
    partition_config
        .partition_columns()
        .iter()
        .all(|column| a.partition_value(column) == b.partition_value(column))
}

/// Group results by partition key.
///
/// Errors if any record does not populate a configured partition column,
/// so misrouted rows fail loudly at write time rather than landing in a
/// synthetic `col=unknown` partition.
///
/// # Single-partition fast path
///
/// Every current caller batches so that one `store_batch` is one partition:
/// GWAS and meta flush per (sample set, chromosome), and pheno-assoc's
/// scheduler batches per response. For that shape the general path below is
/// pure overhead — it builds a fresh key `String` (a `format!` per partition
/// column plus a `join`) and hashes it *per record*, then pushes clones one at
/// a time, to reconstruct a grouping that has one group.
///
/// So confirm the batch is single-partition with `same_partition`,
/// which allocates nothing, and if so build the key **once** and take the rows
/// in one bulk `to_vec`. At GWAS's 10,000-row flush that turns ~40,000 key
/// allocations into one.
///
/// A genuinely multi-partition batch pays an extra partition-value comparison
/// (no allocation) before falling through, and `all` short-circuits at the
/// first record that differs — so the probe costs one comparison, not a full
/// scan, on the batches it declines. The exception is a batch whose *last*
/// record is the only one that differs, which is the worst case and still just
/// `n` pointer-and-`str` comparisons against no allocation.
pub(super) fn group_by_partition<T: ArrowResultRecord + Clone>(
    partition_config: &PartitionConfig,
    results: &[T],
) -> Result<HashMap<String, Vec<T>>, Box<dyn Error>> {
    let Some((first, rest)) = results.split_first() else {
        return Ok(HashMap::new());
    };

    if rest
        .iter()
        .all(|result| same_partition(partition_config, first, result))
    {
        // `first` still goes through the full key builder, so a record missing
        // a configured partition value errors here exactly as it would below.
        let key = partition_config.extract_partition_key(first)?;
        let mut groups = HashMap::with_capacity(1);
        groups.insert(key, results.to_vec());
        return Ok(groups);
    }

    let mut groups: HashMap<String, Vec<T>> = HashMap::new();

    for result in results {
        let key = partition_config.extract_partition_key(result)?;
        groups.entry(key).or_default().push(result.clone());
    }

    Ok(groups)
}
