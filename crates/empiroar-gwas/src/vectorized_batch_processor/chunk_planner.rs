//! Shared phenotype-major chunk sizing.
//!
//! Owns only indices. The caller supplies one block carrier count per variant
//! and turns the `(phenotype_idx, variant_range)` pairs into its own tasks.
//! The planner does not know about projections, SPA, or regression.

/// Default block carrier count at or above which a variant is its own
/// stealable task. The CLI flag `--common-carrier-threshold` overrides it.
/// The count is hets plus alternate homozygotes in the block, not MAC.
/// Chosen from the 234k imputed chr21 sweep, where 1000 was faster than
/// 10, 64, 100, 500, and 10000.
pub(super) const DEFAULT_COMMON_CARRIER_THRESHOLD: u64 = 1000;

/// Rare-run cap: `selected_len / (n_threads * 4)`, and at least 1, where
/// `selected_len` is the number of selected variants in the block. The cap
/// counts selected variants only, so sizing it from the full block length
/// would leave a sparse selection with fewer tasks than threads. A common
/// variant is still its own task; this cap only closes a run of
/// below-threshold variants.
pub(super) fn rare_variants_per_chunk(selected_len: usize, n_threads: usize) -> usize {
    (selected_len / (n_threads.max(1) * 4)).max(1)
}

/// One unit of phenotype-major work: one phenotype over a contiguous
/// variant-index slice. A selected common variant is length 1. A rare run
/// holds at most `rare_run_cap` selected below-threshold variants.
/// Unselected indices inside the slice do not count toward that cap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PhenotypeVariantChunk {
    pub phenotype_idx: usize,
    pub variant_range: std::ops::Range<usize>,
}

/// Carrier count for one variant: hets plus alternate homozygotes.
/// `Some(mask)` intersects both bitmaps with the caller's mask. A block with
/// two or more phenotypes passes the shared ancestry or covariate-eligible
/// mask and reuses that count. A block with one phenotype passes that
/// phenotype's cohort instead. `None` is the full decoded block. An index
/// present in both genotype bitmaps is counted twice, matching the unmasked
/// sum.
pub(super) fn carrier_count(
    variant: &empiroar_core::genetic_utils::ETXRoaringGenotype,
    sample_mask: Option<&croaring::Bitmap>,
) -> u64 {
    match sample_mask {
        Some(mask) => {
            variant.hets.and_cardinality(mask) + variant.encoded_homs.and_cardinality(mask)
        }
        None => variant.hets.cardinality() + variant.encoded_homs.cardinality(),
    }
}

/// Plan phenotype-major tasks from per-variant block carrier counts.
///
/// A selected variant whose count is at or above `common_carrier_threshold`
/// is its own length-1 range. An unselected variant is never isolated, even
/// when its count meets the threshold, and it does not consume a
/// `rare_run_cap` slot. It stays inside a rare run that already
/// holds a selected index. A leading or trailing unselected slice is not
/// emitted. Rare runs stay contiguous and close once they hold that many
/// selected below-threshold variants or hit an isolated variant. Ranges may
/// therefore skip unselected slices.
/// Selected indices are still covered exactly once, in order, with no
/// overlap. Empty when either dimension is zero or nothing is selected. A
/// threshold of 0 isolates every selected variant.
pub(super) fn plan_phenotype_variant_chunks(
    n_phenotypes: usize,
    carrier_counts: &[u64],
    common_carrier_threshold: u64,
    rare_run_cap: usize,
    is_selected: impl Fn(usize) -> bool,
) -> Vec<PhenotypeVariantChunk> {
    let batch_len = carrier_counts.len();
    if n_phenotypes == 0 || batch_len == 0 {
        return Vec::new();
    }
    let isolates = |idx: usize| is_selected(idx) && carrier_counts[idx] >= common_carrier_threshold;
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    let mut start = 0usize;
    while start < batch_len {
        if !is_selected(start) {
            start += 1;
            continue;
        }
        if isolates(start) {
            ranges.push(start..start + 1);
            start += 1;
            continue;
        }
        let mut end = start + 1;
        let mut selected_in_run = 1usize;
        let mut last_selected = start;
        while end < batch_len && !isolates(end) && selected_in_run < rare_run_cap.max(1) {
            if is_selected(end) {
                selected_in_run += 1;
                last_selected = end;
            }
            end += 1;
        }
        // Exclusive end is one past the last selected index in the run.
        // A cap hit, an isolate, and the batch end all close on that index.
        let emit_end = last_selected + 1;
        ranges.push(start..emit_end);
        start = end;
    }
    // Phenotype-major on purpose: every range for one phenotype is emitted
    // before the next, so one worker holds that phenotype's projection
    // across its ranges. Do not interleave phenotypes.
    let mut tasks = Vec::with_capacity(n_phenotypes * ranges.len());
    for phenotype_idx in 0..n_phenotypes {
        for range in &ranges {
            tasks.push(PhenotypeVariantChunk {
                phenotype_idx,
                variant_range: range.clone(),
            });
        }
    }
    tasks
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;

    fn rare(n: usize) -> Vec<u64> {
        vec![1; n]
    }

    #[test]
    fn empty_inputs_plan_nothing() {
        assert!(plan_phenotype_variant_chunks(
            0,
            &[],
            DEFAULT_COMMON_CARRIER_THRESHOLD,
            64,
            |_| true
        )
        .is_empty());
        assert!(plan_phenotype_variant_chunks(
            0,
            &rare(10),
            DEFAULT_COMMON_CARRIER_THRESHOLD,
            64,
            |_| true
        )
        .is_empty());
        assert!(plan_phenotype_variant_chunks(
            3,
            &[],
            DEFAULT_COMMON_CARRIER_THRESHOLD,
            64,
            |_| true
        )
        .is_empty());
    }

    #[test]
    fn rare_run_cap_is_selected_len_over_four_tasks_per_thread() {
        assert_eq!(rare_variants_per_chunk(20_000, 8), 625);
        assert_eq!(rare_variants_per_chunk(20_000, 32), 156);
        assert_eq!(rare_variants_per_chunk(3, 8), 1);
        assert_eq!(rare_variants_per_chunk(100, 0), 25);
    }

    #[test]
    fn rare_runs_stay_contiguous_and_respect_the_cap() {
        let chunks = plan_phenotype_variant_chunks(
            1,
            &rare(130),
            DEFAULT_COMMON_CARRIER_THRESHOLD,
            64,
            |_| true,
        );
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].variant_range, 0..64);
        assert_eq!(chunks[1].variant_range, 64..128);
        assert_eq!(chunks[2].variant_range, 128..130);
    }

    #[test]
    fn one_below_the_threshold_stays_in_the_rare_run() {
        let mut counts = rare(3);
        counts[1] = DEFAULT_COMMON_CARRIER_THRESHOLD - 1;
        let chunks =
            plan_phenotype_variant_chunks(1, &counts, DEFAULT_COMMON_CARRIER_THRESHOLD, 64, |_| {
                true
            });
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].variant_range, 0..3);
    }

    #[test]
    fn an_all_common_batch_is_one_task_per_variant() {
        let counts = vec![DEFAULT_COMMON_CARRIER_THRESHOLD; 4];
        let chunks =
            plan_phenotype_variant_chunks(2, &counts, DEFAULT_COMMON_CARRIER_THRESHOLD, 64, |_| {
                true
            });
        assert_eq!(chunks.len(), 8);
        for phenotype_idx in 0..2 {
            let ranges: Vec<_> = chunks
                .iter()
                .filter(|c| c.phenotype_idx == phenotype_idx)
                .map(|c| c.variant_range.clone())
                .collect();
            assert_eq!(ranges, vec![0..1, 1..2, 2..3, 3..4]);
        }
    }

    #[test]
    fn a_common_variant_is_its_own_task() {
        let mut counts = rare(5);
        counts[2] = DEFAULT_COMMON_CARRIER_THRESHOLD;
        let chunks =
            plan_phenotype_variant_chunks(1, &counts, DEFAULT_COMMON_CARRIER_THRESHOLD, 64, |_| {
                true
            });
        let ranges: Vec<_> = chunks.iter().map(|c| c.variant_range.clone()).collect();
        assert_eq!(ranges, vec![0..2, 2..3, 3..5]);
    }

    #[test]
    fn ranges_cover_the_batch_per_phenotype_without_gaps() {
        let mut counts = rare(10);
        counts[4] = DEFAULT_COMMON_CARRIER_THRESHOLD + 10;
        let chunks =
            plan_phenotype_variant_chunks(2, &counts, DEFAULT_COMMON_CARRIER_THRESHOLD, 64, |_| {
                true
            });
        for phenotype_idx in 0..2 {
            let ranges: Vec<_> = chunks
                .iter()
                .filter(|c| c.phenotype_idx == phenotype_idx)
                .map(|c| c.variant_range.clone())
                .collect();
            assert_eq!(ranges.first().map(|r| r.start), Some(0));
            assert_eq!(ranges.last().map(|r| r.end), Some(10));
            for pair in ranges.windows(2) {
                assert_eq!(pair[0].end, pair[1].start);
            }
        }
    }

    #[test]
    fn a_higher_threshold_keeps_a_medium_count_in_the_rare_run() {
        let counts = vec![499u64, 1, 1];
        let isolated = plan_phenotype_variant_chunks(1, &counts, 64, 64, |_| true);
        assert_eq!(
            isolated
                .iter()
                .map(|c| c.variant_range.clone())
                .collect::<Vec<_>>(),
            vec![0..1, 1..3]
        );
        let grouped = plan_phenotype_variant_chunks(1, &counts, 500, 64, |_| true);
        assert_eq!(grouped.len(), 1);
        assert_eq!(grouped[0].variant_range, 0..3);
    }

    #[test]
    fn a_zero_threshold_isolates_every_selected_variant() {
        let chunks = plan_phenotype_variant_chunks(1, &rare(3), 0, 64, |_| true);
        let ranges: Vec<_> = chunks.iter().map(|c| c.variant_range.clone()).collect();
        assert_eq!(ranges, vec![0..1, 1..2, 2..3]);
    }

    #[test]
    fn unselected_indices_between_selected_rare_variants_do_not_split_the_run() {
        let counts = rare(66);
        let chunks = plan_phenotype_variant_chunks(1, &counts, 64, 64, |idx| idx == 0 || idx == 65);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].variant_range, 0..66);
    }

    #[test]
    fn unselected_tail_after_a_full_rare_chunk_is_not_emitted() {
        let chunks = plan_phenotype_variant_chunks(1, &rare(128), 64, 64, |idx| idx < 64);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].phenotype_idx, 0);
        assert_eq!(chunks[0].variant_range, 0..64);
        assert!(chunks.iter().all(|chunk| chunk.variant_range.end <= 64));
    }

    #[test]
    fn hole_before_the_64th_selected_does_not_pull_in_the_following_index() {
        // 0..63 selected, 63 unselected, 64 selected, 65..129 unselected.
        // The 64th selected index is 64, so the exclusive end is 65. The hole
        // at 63 sits inside that contiguous range; index 65 must not.
        let chunks =
            plan_phenotype_variant_chunks(1, &rare(129), 64, 64, |idx| idx < 63 || idx == 64);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].variant_range, 0..65);
        assert!(chunks[0].variant_range.contains(&64));
        assert!(chunks.iter().all(|chunk| chunk.variant_range.end <= 65));
        assert!(chunks
            .iter()
            .all(|chunk| !chunk.variant_range.contains(&65)));
    }

    #[test]
    fn sixty_three_selected_then_unselected_then_one_selected_covers_both_selected_indices() {
        // 63 selected rares (0..63), an unselected hole at the cap boundary
        // (63), one selected rare (64), then a trailing unselected index (65).
        // Threshold 64, so nothing isolates. selected_in_run reaches 63 at
        // index 62; the hole does not consume a cap slot, so index 64 is the
        // 64th selected and closes the run. Exclusive end is last_selected + 1
        // (65). The hole stays inside that span; index 65 is not covered.
        let selected = |idx: usize| idx < 63 || idx == 64;
        let chunks = plan_phenotype_variant_chunks(2, &rare(66), 64, 64, selected);
        let expected = vec![0..65];
        for phenotype_idx in 0..2 {
            let ranges: Vec<_> = chunks
                .iter()
                .filter(|chunk| chunk.phenotype_idx == phenotype_idx)
                .map(|chunk| chunk.variant_range.clone())
                .collect();
            assert_eq!(ranges, expected);
            assert!(ranges.windows(2).all(|pair| pair[0].end <= pair[1].start));
            for idx in 0..66 {
                let hits = ranges.iter().filter(|range| range.contains(&idx)).count();
                if selected(idx) {
                    assert_eq!(hits, 1, "selected index {idx} covered {hits} times");
                } else if idx == 65 {
                    assert_eq!(hits, 0, "trailing unselected index 65 must not be covered");
                }
            }
            assert!(
                ranges.iter().all(|range| range.contains(&63)),
                "unselected index 63 sits inside the rare run, not its own task"
            );
        }
    }

    #[test]
    fn sixty_five_selected_rares_split_on_the_selected_cap() {
        let chunks = plan_phenotype_variant_chunks(1, &rare(65), 64, 64, |_| true);
        assert_eq!(
            chunks
                .iter()
                .map(|c| c.variant_range.clone())
                .collect::<Vec<_>>(),
            vec![0..64, 64..65]
        );
    }

    #[test]
    fn sixty_five_selected_rares_with_a_hole_before_the_last_still_cover_every_selected_index() {
        // 0..64 selected (64 indices), 64 unselected, 65 selected, 66 unselected.
        // The cap closes on the 64th selected index (index 63) without
        // consuming the hole at 64 or the selected index at 65. The next
        // iteration skips that hole and emits 65 as its own range. Index 66
        // is not covered.
        let selected = |idx: usize| idx < 64 || idx == 65;
        let chunks = plan_phenotype_variant_chunks(1, &rare(67), 64, 64, selected);
        let ranges: Vec<_> = chunks.iter().map(|c| c.variant_range.clone()).collect();
        assert_eq!(ranges, vec![0..64, 65..66]);
        assert!(!ranges.iter().any(|range| range.contains(&64)));
        assert!(ranges.iter().any(|range| range.contains(&65)));
        assert!(ranges.iter().all(|range| !range.contains(&66)));
    }

    #[test]
    fn selected_rare_after_a_capped_run_and_a_hole_is_its_own_task() {
        // Same layout as the hole-before-the-last case, named for the cap
        // restart: indices 0..64 selected, 64 unselected, 65 selected.
        let chunks =
            plan_phenotype_variant_chunks(1, &rare(67), 64, 64, |idx| idx < 64 || idx == 65);
        let ranges: Vec<_> = chunks.iter().map(|c| c.variant_range.clone()).collect();
        assert_eq!(ranges, vec![0..64, 65..66]);
    }

    #[test]
    fn an_entirely_unselected_batch_emits_no_tasks() {
        let chunks = plan_phenotype_variant_chunks(2, &rare(64), 64, 64, |_| false);
        assert!(chunks.is_empty());
    }

    #[test]
    fn a_leading_unselected_slice_is_not_a_task() {
        let chunks = plan_phenotype_variant_chunks(1, &rare(4), 64, 64, |idx| idx >= 2);
        assert_eq!(
            chunks
                .iter()
                .map(|c| c.variant_range.clone())
                .collect::<Vec<_>>(),
            vec![2..4]
        );
    }

    #[test]
    fn an_isolate_after_a_rare_run_is_not_inside_that_run() {
        // 0 selected rare, 1 unselected and at/above threshold, 2 selected
        // rare, 3 selected isolate. The hole at 1 stays inside 0..3; index 3
        // is its own task and is not also inside the rare run.
        let counts = vec![1u64, 64, 1, 64];
        let chunks = plan_phenotype_variant_chunks(1, &counts, 64, 64, |idx| idx != 1);
        let ranges: Vec<_> = chunks.iter().map(|c| c.variant_range.clone()).collect();
        assert_eq!(ranges, vec![0..3, 3..4]);
        assert!(ranges.windows(2).all(|pair| pair[0].end <= pair[1].start));
        assert_eq!(ranges.iter().filter(|range| range.contains(&3)).count(), 1);
    }

    #[test]
    fn an_unselected_common_variant_folds_into_the_rare_run() {
        let counts = vec![1u64, 5000, 1];
        let absorbed = plan_phenotype_variant_chunks(1, &counts, 64, 64, |idx| idx != 1);
        assert_eq!(
            absorbed
                .iter()
                .map(|c| c.variant_range.clone())
                .collect::<Vec<_>>(),
            vec![0..3]
        );
        let isolated = plan_phenotype_variant_chunks(1, &counts, 64, 64, |idx| idx == 0);
        assert_eq!(
            isolated
                .iter()
                .map(|c| c.variant_range.clone())
                .collect::<Vec<_>>(),
            vec![0..1]
        );
    }

    fn genotype_with_carriers(hets: &[u32], encoded_homs: &[u32]) -> ETXRoaringGenotype {
        let mut genotype = ETXRoaringGenotype::new("chr1:1:A:C".to_string());
        for &idx in hets {
            genotype.hets.add(idx);
        }
        for &idx in encoded_homs {
            genotype.encoded_homs.add(idx);
        }
        genotype
    }

    #[test]
    fn unmasked_carrier_count_sums_both_bitmaps_including_overlap() {
        let genotype = genotype_with_carriers(&[1, 2, 3], &[3, 4]);
        assert_eq!(carrier_count(&genotype, None), 5);
        assert_eq!(
            carrier_count(&genotype, None),
            genotype.hets.cardinality() + genotype.encoded_homs.cardinality()
        );
    }

    #[test]
    fn a_mask_that_drops_carriers_keeps_the_variant_in_the_rare_run() {
        let mut variants = [
            genotype_with_carriers(&[], &[]),
            genotype_with_carriers(&(0..80).collect::<Vec<_>>(), &[]),
            genotype_with_carriers(&[200], &[]),
        ];
        variants[0].variant_id = "chr1:1:A:C".to_string();
        let mut mask = croaring::Bitmap::new();
        for idx in 0..10 {
            mask.add(idx);
        }
        mask.add(200);
        let masked: Vec<u64> = variants
            .iter()
            .map(|variant| carrier_count(variant, Some(&mask)))
            .collect();
        let unmasked: Vec<u64> = variants
            .iter()
            .map(|variant| carrier_count(variant, None))
            .collect();
        assert_eq!(unmasked[1], 80);
        assert_eq!(masked[1], 10);
        let without_mask = plan_phenotype_variant_chunks(1, &unmasked, 64, 64, |_| true);
        assert_eq!(
            without_mask
                .iter()
                .map(|c| c.variant_range.clone())
                .collect::<Vec<_>>(),
            vec![0..1, 1..2, 2..3]
        );
        let with_mask = plan_phenotype_variant_chunks(1, &masked, 64, 64, |_| true);
        assert_eq!(
            with_mask
                .iter()
                .map(|c| c.variant_range.clone())
                .collect::<Vec<_>>(),
            vec![0..3]
        );
    }
}
