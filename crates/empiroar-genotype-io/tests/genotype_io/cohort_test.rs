//! Cohort invariants: one sample set, disjoint spans, one ordinal space.
//!
//! These rules are tested here against a fake shard rather than a VCF: the
//! rules are a property of ROAR's storage model, not of any container, and a
//! test that needed a real file to exercise them would not have proved it.

use empiroar_genotype_io::cohort::{
    validate_sample_sets, CohortError, CohortLayout, CohortShard, ShardSpan,
};

/// A shard reduced to exactly what the cohort rules ask about.
struct FakeShard {
    uri: String,
    samples: Vec<String>,
    chroms: Vec<String>,
    /// `(chrom, rows, min_pos, max_pos)`.
    blocks: Vec<(String, usize, u32, u32)>,
}

impl FakeShard {
    fn new(uri: &str, samples: &[&str], blocks: &[(&str, usize, u32, u32)]) -> Self {
        let blocks: Vec<(String, usize, u32, u32)> = blocks
            .iter()
            .map(|(c, rows, lo, hi)| ((*c).to_string(), *rows, *lo, *hi))
            .collect();
        Self {
            uri: uri.to_string(),
            samples: samples.iter().map(|s| (*s).to_string()).collect(),
            chroms: blocks.iter().map(|(c, ..)| c.clone()).collect(),
            blocks,
        }
    }
}

impl CohortShard for FakeShard {
    fn uri(&self) -> &str {
        &self.uri
    }
    fn sample_ids(&self) -> &[String] {
        &self.samples
    }
    fn chromosomes(&self) -> &[String] {
        &self.chroms
    }
    fn rows_for(&self, chrom: &str) -> usize {
        self.blocks
            .iter()
            .find(|(c, ..)| c == chrom)
            .map(|(_, rows, ..)| *rows)
            .unwrap_or(0)
    }
    fn pos_span(&self, chrom: &str) -> Option<(u32, u32)> {
        self.blocks
            .iter()
            .find(|(c, ..)| c == chrom)
            .map(|(_, _, lo, hi)| (*lo, *hi))
    }
}

#[test]
fn one_cohort_across_several_shards_is_accepted_and_reports_its_sample_order() {
    let shards = vec![
        FakeShard::new("a.bgen", &["s1", "s2"], &[("chr1", 10, 100, 200)]),
        FakeShard::new("b.bgen", &["s1", "s2"], &[("chr1", 5, 300, 400)]),
    ];
    let samples = validate_sample_sets(&shards).expect("one cohort must validate");
    assert_eq!(samples, vec!["s1".to_string(), "s2".to_string()]);
}

/// A permutation is refused rather than silently reordered. ROAR genotypes are
/// bitmaps over one master sample order, so concatenating a permuted shard
/// would corrupt every genotype in it with nothing to report.
#[test]
fn the_same_samples_in_a_different_order_are_refused_as_an_order_mismatch() {
    let shards = vec![
        FakeShard::new("a.bgen", &["s1", "s2", "s3"], &[("chr1", 1, 1, 1)]),
        FakeShard::new("b.bgen", &["s1", "s3", "s2"], &[("chr1", 1, 2, 2)]),
    ];
    match validate_sample_sets(&shards).expect_err("a permutation must be refused") {
        CohortError::SampleOrderMismatch {
            column,
            expected,
            found,
            ..
        } => {
            assert_eq!(column, 2, "columns are reported 1-based");
            assert_eq!(expected, "s2");
            assert_eq!(found, "s3");
        }
        other => panic!("expected an order mismatch, got {other:?}"),
    }
}

/// Distinct from the permutation case on purpose: the fix is entirely different,
/// and conflating them sends the user looking for samples that are all present.
#[test]
fn genuinely_different_sample_sets_report_which_ids_are_missing_and_extra() {
    let shards = vec![
        FakeShard::new("a.bgen", &["s1", "s2"], &[("chr1", 1, 1, 1)]),
        FakeShard::new("b.bgen", &["s1", "s9"], &[("chr1", 1, 2, 2)]),
    ];
    match validate_sample_sets(&shards).expect_err("a foreign cohort must be refused") {
        CohortError::SampleSetMismatch { missing, extra, .. } => {
            assert_eq!(missing, vec!["s2".to_string()]);
            assert_eq!(extra, vec!["s9".to_string()]);
        }
        other => panic!("expected a set mismatch, got {other:?}"),
    }
}

#[test]
fn shards_are_laid_out_by_position_so_ordinals_do_not_depend_on_glob_order() {
    // Deliberately handed to the layout in the wrong order.
    let shards = vec![
        FakeShard::new("late.bgen", &["s1"], &[("chr1", 4, 500, 600)]),
        FakeShard::new("early.bgen", &["s1"], &[("chr1", 3, 100, 200)]),
    ];
    let layout = CohortLayout::build(&shards).expect("disjoint shards must lay out");

    assert_eq!(layout.rows_per_chrom("chr1"), 7);
    assert_eq!(
        layout.spans("chr1"),
        &[
            ShardSpan {
                shard: 1,
                start: 0,
                rows: 3
            },
            ShardSpan {
                shard: 0,
                start: 3,
                rows: 4
            },
        ],
        "the lower-positioned shard must own the lower ordinals whatever order it arrived in"
    );
}

#[test]
fn an_ordinal_resolves_to_the_shard_that_holds_it() {
    let shards = vec![
        FakeShard::new("a.bgen", &["s1"], &[("chr1", 3, 100, 200)]),
        FakeShard::new("b.bgen", &["s1"], &[("chr1", 4, 500, 600)]),
    ];
    let layout = CohortLayout::build(&shards).unwrap();

    assert_eq!(layout.locate_span("chr1", 0).unwrap().shard, 0);
    assert_eq!(layout.locate_span("chr1", 2).unwrap().shard, 0);
    assert_eq!(layout.locate_span("chr1", 3).unwrap().shard, 1);
    assert_eq!(layout.locate_span("chr1", 6).unwrap().shard, 1);
    assert!(
        layout.locate_span("chr1", 7).is_none(),
        "one past the last row belongs to no shard"
    );
}

#[test]
fn every_ordinal_in_a_three_shard_chromosome_resolves() {
    let shards = vec![
        FakeShard::new("a.bgen", &["s1"], &[("chr1", 3, 100, 200)]),
        FakeShard::new("b.bgen", &["s1"], &[("chr1", 4, 500, 600)]),
        FakeShard::new("c.bgen", &["s1"], &[("chr1", 2, 900, 1000)]),
    ];
    let layout = CohortLayout::build(&shards).unwrap();
    let want = [
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 1),
        (4, 1),
        (5, 1),
        (6, 1),
        (7, 2),
        (8, 2),
    ];
    for (ordinal, shard) in want {
        assert_eq!(
            layout.locate_span("chr1", ordinal).unwrap().shard,
            shard,
            "ordinal {ordinal}"
        );
    }
    assert!(layout.locate_span("chr1", 9).is_none());
}

#[test]
fn overlapping_position_spans_are_refused_before_anything_is_written() {
    let shards = vec![
        FakeShard::new("a.bgen", &["s1"], &[("chr1", 3, 100, 400)]),
        FakeShard::new("b.bgen", &["s1"], &[("chr1", 3, 300, 600)]),
    ];
    match CohortLayout::build(&shards).expect_err("overlapping shards must be refused") {
        CohortError::OverlappingSpans {
            chrom,
            first_span,
            second_span,
            ..
        } => {
            assert_eq!(chrom, "chr1");
            assert_eq!(first_span, (100, 400));
            assert_eq!(second_span, (300, 600));
        }
        other => panic!("expected an overlap, got {other:?}"),
    }
}

/// Touching at a single position still overlaps: two shards must partition the
/// genome, or the same variant is written twice.
#[test]
fn spans_sharing_one_position_are_an_overlap() {
    let shards = vec![
        FakeShard::new("a.bgen", &["s1"], &[("chr1", 2, 100, 300)]),
        FakeShard::new("b.bgen", &["s1"], &[("chr1", 2, 300, 500)]),
    ];
    assert!(matches!(
        CohortLayout::build(&shards),
        Err(CohortError::OverlappingSpans { .. })
    ));
}

#[test]
fn adjacent_spans_are_not_an_overlap() {
    let shards = vec![
        FakeShard::new("a.bgen", &["s1"], &[("chr1", 2, 100, 299)]),
        FakeShard::new("b.bgen", &["s1"], &[("chr1", 2, 300, 500)]),
    ];
    let layout = CohortLayout::build(&shards).expect("adjacent shards must plan");
    assert_eq!(layout.rows_per_chrom("chr1"), 4);
}

/// A zero-row block would make `locate_span` answer for an ordinal it holds no
/// rows for, and the reader's `take` would then be zero — advancing nothing and
/// spinning forever.
#[test]
fn a_shard_contributing_no_rows_for_a_chromosome_gets_no_span() {
    let shards = vec![
        FakeShard::new("empty.bgen", &["s1"], &[("chr1", 0, 100, 200)]),
        FakeShard::new("full.bgen", &["s1"], &[("chr1", 5, 300, 400)]),
    ];
    let layout = CohortLayout::build(&shards).unwrap();
    assert_eq!(layout.spans("chr1").len(), 1);
    assert_eq!(layout.spans("chr1")[0].shard, 1);
    assert_eq!(layout.spans("chr1")[0].start, 0);
}

/// A chromosome every shard dropped must not appear at all: the key alone would
/// advertise a chromosome the writer then plans zero files for.
#[test]
fn a_chromosome_with_no_rows_anywhere_is_absent_from_the_layout() {
    let shards = vec![FakeShard::new(
        "a.bgen",
        &["s1"],
        &[("chr1", 0, 100, 200), ("chr2", 3, 100, 200)],
    )];
    let layout = CohortLayout::build(&shards).unwrap();
    assert_eq!(layout.chromosomes(), &["chr2".to_string()]);
    assert_eq!(layout.total_rows(), 3);
}

#[test]
fn chromosomes_are_reported_in_canonical_order_not_hash_order() {
    let shards = vec![FakeShard::new(
        "a.bgen",
        &["s1"],
        &[
            ("chr10", 1, 1, 1),
            ("chr2", 1, 1, 1),
            ("chrX", 1, 1, 1),
            ("chr1", 1, 1, 1),
        ],
    )];
    let layout = CohortLayout::build(&shards).unwrap();
    assert_eq!(
        layout.chromosomes(),
        &[
            "chr1".to_string(),
            "chr2".to_string(),
            "chr10".to_string(),
            "chrX".to_string()
        ],
        "chr10 must sort after chr2, which string ordering would get wrong"
    );
}

#[test]
fn the_cohort_position_span_covers_every_contributing_shard() {
    let shards = vec![
        FakeShard::new("a.bgen", &["s1"], &[("chr1", 2, 100, 200)]),
        FakeShard::new("b.bgen", &["s1"], &[("chr1", 2, 800, 900)]),
    ];
    let layout = CohortLayout::build(&shards).unwrap();
    assert_eq!(layout.pos_span(&shards, "chr1"), Some((100, 900)));
    assert_eq!(layout.pos_span(&shards, "chr9"), None);
}
