use super::derive_row_groups_per_batch;

#[test]
fn batch_spans_enough_row_groups_to_fill_a_block() {
    // 1M variants over 10 files at 10 row groups per file => 10k per row
    // group, so a 50k block needs 5 of them.
    assert_eq!(derive_row_groups_per_batch(1_000_000, 10, 50_000), 5);
}

#[test]
fn unpopulated_metadata_assumes_300_variants_per_row_group() {
    assert_eq!(derive_row_groups_per_batch(0, 10, 3_000), 10);
    assert_eq!(derive_row_groups_per_batch(1_000_000, 0, 3_000), 10);
}

#[test]
fn row_groups_larger_than_a_block_still_read_one() {
    // 1M variants in a single file => 100k per row group, larger than the
    // block; a stream cannot read less than one row group.
    assert_eq!(derive_row_groups_per_batch(1_000_000, 1, 50_000), 1);
}

#[test]
fn a_dataset_smaller_than_its_row_group_count_falls_back_to_1000() {
    // 50 variants over 10 files floors the per-row-group estimate to zero;
    // the fallback divisor must not divide by it.
    assert_eq!(derive_row_groups_per_batch(50, 10, 50_000), 50);
    assert_eq!(derive_row_groups_per_batch(50, 10, 100), 1);
}
