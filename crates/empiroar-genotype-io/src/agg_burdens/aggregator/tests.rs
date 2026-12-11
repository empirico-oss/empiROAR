use std::num::NonZeroUsize;

use ahash::AHashMap;
use croaring::Bitmap;

use super::{burden_block_size, BurdenAccumulator, SparseAccumulators, DEFAULT_BURDEN_BLOCK_SIZE};

/// `(hets, encoded_homs, missings, chrom, min_pos, cross_chrom)`.
type View = (Vec<u32>, Vec<u32>, Vec<u32>, Option<String>, u32, bool);

fn accumulator(
    hets: &[u32],
    encoded_homs: &[u32],
    missings: &[u32],
    chrom: &str,
    min_pos: u32,
    cross_chrom: bool,
) -> BurdenAccumulator {
    BurdenAccumulator {
        hets: Bitmap::of(hets),
        encoded_homs: Bitmap::of(encoded_homs),
        missings: Bitmap::of(missings),
        chrom: Some(chrom.to_owned()),
        min_pos,
        cross_chrom,
    }
}

fn sparse(entries: Vec<(u32, BurdenAccumulator)>) -> SparseAccumulators {
    SparseAccumulators(entries.into_iter().collect::<AHashMap<_, _>>())
}

fn view(accumulators: SparseAccumulators) -> Vec<(u32, View)> {
    accumulators
        .into_ordered()
        .into_iter()
        .map(|(idx, acc)| {
            (
                idx,
                (
                    acc.hets.to_vec(),
                    acc.encoded_homs.to_vec(),
                    acc.missings.to_vec(),
                    acc.chrom,
                    acc.min_pos,
                    acc.cross_chrom,
                ),
            )
        })
        .collect()
}

/// `left.merge(right)` and `right.merge(left)`, which must agree. One call
/// takes the swap branch, so the larger map always receives the smaller one.
fn merged_both_ways(
    left: impl Fn() -> SparseAccumulators,
    right: impl Fn() -> SparseAccumulators,
) -> Vec<(u32, View)> {
    let forward = view(left().merge(right()));
    let reverse = view(right().merge(left()));
    assert_eq!(forward, reverse, "merge must not depend on argument order");
    forward
}

fn expected(
    hets: &[u32],
    encoded_homs: &[u32],
    missings: &[u32],
    chrom: &str,
    min_pos: u32,
    cross_chrom: bool,
) -> View {
    (
        hets.to_vec(),
        encoded_homs.to_vec(),
        missings.to_vec(),
        Some(chrom.to_owned()),
        min_pos,
        cross_chrom,
    )
}

#[test]
fn a_burden_on_both_sides_takes_the_lowest_chromosome_and_its_position() {
    // Burden 0 is on chr2 at 50 on one side and chr1 at 300 on the other.
    // Either may be in the larger map, the one that receives the merge; when
    // it holds chr2, its minimum position is replaced, not kept. Hom-alts
    // are the union of both sides.
    let chr1: fn() -> BurdenAccumulator = || accumulator(&[2], &[5], &[7, 8], "chr1", 300, false);
    let chr2: fn() -> BurdenAccumulator = || accumulator(&[1], &[6], &[7], "chr2", 50, false);
    for (in_smaller, in_larger) in [(chr1, chr2), (chr2, chr1)] {
        let merged = merged_both_ways(
            || sparse(vec![(0, in_smaller())]),
            || {
                sparse(vec![
                    (0, in_larger()),
                    (1, accumulator(&[3], &[], &[], "chr3", 10, false)),
                ])
            },
        );

        assert_eq!(
            merged,
            [
                (0, expected(&[1, 2], &[5, 6], &[7], "chr1", 300, true)),
                (1, expected(&[3], &[], &[], "chr3", 10, false)),
            ]
        );
    }
}

#[test]
fn a_cross_chromosome_flag_from_either_side_survives_the_merge() {
    let merged = merged_both_ways(
        || sparse(vec![(4, accumulator(&[1], &[], &[], "chr1", 100, true))]),
        || {
            sparse(vec![
                (4, accumulator(&[2], &[], &[], "chr1", 40, false)),
                (5, accumulator(&[3], &[], &[], "chr1", 10, false)),
            ])
        },
    );

    assert_eq!(
        merged[0],
        (4, expected(&[1, 2], &[], &[], "chr1", 40, true))
    );
}

#[test]
fn burdens_on_one_side_only_are_kept_as_they_are() {
    let merged = merged_both_ways(
        || sparse(vec![(2, accumulator(&[1], &[], &[5], "chr1", 100, false))]),
        || {
            sparse(vec![
                (0, accumulator(&[2], &[], &[6], "chr2", 200, true)),
                (7, accumulator(&[3], &[], &[], "chrX", 300, false)),
            ])
        },
    );

    assert_eq!(
        merged,
        [
            (0, expected(&[2], &[], &[6], "chr2", 200, true)),
            (2, expected(&[1], &[], &[5], "chr1", 100, false)),
            (7, expected(&[3], &[], &[], "chrX", 300, false)),
        ]
    );
}

#[test]
fn missings_are_anded_so_an_empty_side_clears_them() {
    let merged = merged_both_ways(
        || {
            sparse(vec![(
                0,
                accumulator(&[1], &[], &[2, 3], "chr1", 100, false),
            )])
        },
        || {
            sparse(vec![
                (0, accumulator(&[4], &[], &[], "chr1", 100, false)),
                (1, accumulator(&[5], &[], &[6], "chr1", 100, false)),
            ])
        },
    );

    assert_eq!(
        merged[0],
        (0, expected(&[1, 4], &[], &[], "chr1", 100, false))
    );
}

#[test]
fn a_block_size_of_zero_means_the_default() {
    assert_eq!(burden_block_size(0), DEFAULT_BURDEN_BLOCK_SIZE);
    assert_eq!(DEFAULT_BURDEN_BLOCK_SIZE.get(), 5000);
    assert_eq!(burden_block_size(7), NonZeroUsize::new(7).unwrap());
}
