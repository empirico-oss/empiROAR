//! Falsifiable tests for the `VariantFilter` / `VariantFilterCriteria` builder
//! surface and `RegionalInterval::overlaps`. These constructors are part of the
//! public filtering API but are otherwise exercised only indirectly; each
//! test asserts the resulting filter accepts/rejects concrete variant IDs.

use std::io::Write;

use empiroar_identity::variant_utils::{
    load_regional_intervals, RegionalInterval, VariantFilter, VariantFilterCriteria, VariantType,
};
use tempfile::NamedTempFile;

// --- RegionalInterval::overlaps ---

#[test]
fn regional_interval_overlaps_only_on_same_chrom_and_range_intersection() {
    let base = RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos: 100,
        end_pos: 200,
    };
    // Touching at a single endpoint counts as overlap (inclusive bounds).
    assert!(base.overlaps(&RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos: 200,
        end_pos: 300,
    }));
    // Fully contained.
    assert!(base.overlaps(&RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos: 150,
        end_pos: 160,
    }));
    // Disjoint range on the same chromosome.
    assert!(!base.overlaps(&RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos: 201,
        end_pos: 300,
    }));
    // Overlapping coordinates but different chromosome.
    assert!(!base.overlaps(&RegionalInterval {
        chromosome: "chr2".to_string(),
        start_pos: 150,
        end_pos: 160,
    }));
}

// --- VariantFilterCriteria builders ---

#[test]
fn criteria_with_variant_ids_matches_only_listed_ids() {
    let criteria = VariantFilterCriteria::new()
        .with_variant_ids(vec!["chr1:100:A:T".to_string(), "chr1:200:G:C".to_string()]);
    let filter = VariantFilter::from_criteria(criteria);

    assert!(filter.matches_variant("chr1:100:A:T"));
    assert!(filter.matches_variant("chr1:200:G:C"));
    assert!(!filter.matches_variant("chr1:300:A:T"));
}

#[test]
fn criteria_with_maf_range_is_recorded_but_does_not_reject_by_id_alone() {
    // MAF cannot be evaluated from a variant ID, so a MAF-only criteria must
    // accept any well-formed ID. The builder must still store the bounds.
    let criteria = VariantFilterCriteria::new().with_maf_range(Some(0.01), Some(0.5));
    assert_eq!(criteria.min_maf, Some(0.01));
    assert_eq!(criteria.max_maf, Some(0.5));

    let filter = VariantFilter::from_criteria(criteria);
    assert!(filter.matches_variant("chr1:100:A:T"));
}

#[test]
fn criteria_with_custom_predicate_gates_matches() {
    // The custom predicate is the final gate in matches_variant; only IDs it
    // accepts (here: positions ending in an even digit) may pass.
    let criteria =
        VariantFilterCriteria::new().with_custom_predicate(|id: &str| id.ends_with(":A:T"));
    let filter = VariantFilter::from_criteria(criteria);

    assert!(filter.matches_variant("chr1:100:A:T"));
    assert!(!filter.matches_variant("chr1:100:G:C"));
}

#[test]
fn criteria_debug_renders_predicate_placeholder() {
    // The hand-written Debug impl must not attempt to format the boxed closure;
    // it prints a placeholder instead, while still showing the other fields.
    let criteria = VariantFilterCriteria::new()
        .with_chromosomes(vec!["chr7".to_string()])
        .with_custom_predicate(|_| true);
    let rendered = format!("{:?}", criteria);
    assert!(rendered.contains("Some(<function>)"), "got: {rendered}");
    assert!(rendered.contains("chr7"), "got: {rendered}");
}

// --- VariantFilter convenience constructors ---

#[test]
fn variant_filter_chromosomes_accepts_any_listed_chromosome() {
    let filter = VariantFilter::chromosomes(vec!["chr1".to_string(), "chr2".to_string()]);
    assert!(filter.matches_variant("chr1:10:A:T"));
    assert!(filter.matches_variant("chr2:20:G:C"));
    assert!(!filter.matches_variant("chr3:30:A:T"));
}

#[test]
fn variant_filter_exclude_types_drops_only_excluded_types() {
    // Excluding SNVs must reject a SNV ID while still admitting an insertion
    // (ref len 1, alt len > 1).
    let filter = VariantFilter::exclude_types(vec![VariantType::Snv]);
    assert!(
        !filter.matches_variant("chr1:100:A:T"),
        "SNV must be excluded"
    );
    assert!(
        filter.matches_variant("chr1:100:A:ATT"),
        "insertion must survive SNV exclusion"
    );
}

#[test]
fn variant_filter_from_file_loads_ids_and_matches_them() {
    let mut file = NamedTempFile::new().expect("temp file");
    writeln!(file, "chr1:100:A:T").unwrap();
    writeln!(file, "# comment line").unwrap();
    writeln!(file, "chr2:200:G:C  # inline comment").unwrap();
    file.flush().unwrap();

    let filter = VariantFilter::from_file(file.path().to_str().unwrap())
        .expect("well-formed id file must parse");

    assert!(filter.matches_variant("chr1:100:A:T"));
    assert!(filter.matches_variant("chr2:200:G:C"));
    assert!(!filter.matches_variant("chr3:300:A:T"));
}

#[test]
fn variant_filter_from_file_empty_is_error() {
    let file = NamedTempFile::new().expect("temp file");
    let result = VariantFilter::from_file(file.path().to_str().unwrap());
    assert!(result.is_err(), "empty id file must surface as Err");
}

// --- load_regional_intervals ---

fn interval(chromosome: &str, start_pos: u32, end_pos: u32) -> RegionalInterval {
    RegionalInterval {
        chromosome: chromosome.to_string(),
        start_pos,
        end_pos,
    }
}

#[test]
fn load_regional_intervals_parses_one_inline_interval_with_canonical_chromosome() {
    let intervals = load_regional_intervals("21:1000-2000", "--region").expect("inline interval");
    assert_eq!(intervals, vec![interval("chr21", 1000, 2000)]);
    assert_eq!(intervals[0].to_string(), "chr21:1000-2000");
}

#[test]
fn load_regional_intervals_parses_several_inline_intervals_in_order() {
    let intervals =
        load_regional_intervals("chr2:5-9, chr1:100-200", "--region").expect("inline intervals");
    assert_eq!(
        intervals,
        vec![interval("chr2", 5, 9), interval("chr1", 100, 200)]
    );
}

#[test]
fn load_regional_intervals_reads_a_file_with_comments_and_comma_lines() {
    let mut file = NamedTempFile::new().expect("temp file");
    writeln!(file, "# header").unwrap();
    writeln!(file, "chr1:100-200").unwrap();
    writeln!(file).unwrap();
    writeln!(file, "chrX:5-6,chr3:7-8  # two on one line").unwrap();
    file.flush().unwrap();

    let intervals =
        load_regional_intervals(file.path().to_str().unwrap(), "--region").expect("file");
    assert_eq!(
        intervals,
        vec![
            interval("chr1", 100, 200),
            interval("chrX", 5, 6),
            interval("chr3", 7, 8)
        ]
    );
}

#[test]
fn load_regional_intervals_rejects_an_invalid_interval() {
    for raw in ["chr1:200-100", "chr1:100", "chrQ:1-2", "chr1:0-5"] {
        let err = load_regional_intervals(raw, "--region").expect_err(raw);
        assert!(err.to_string().contains("--region"), "{raw}: {err}");
    }
}

#[test]
fn load_regional_intervals_reports_the_bad_file_line() {
    let mut file = NamedTempFile::new().expect("temp file");
    writeln!(file, "chr1:100-200").unwrap();
    writeln!(file, "chr1:abc-200").unwrap();
    file.flush().unwrap();
    let err =
        load_regional_intervals(file.path().to_str().unwrap(), "--region").expect_err("bad line");
    assert!(err.to_string().contains("line 2"), "{err}");
}

#[test]
fn load_regional_intervals_rejects_a_file_with_no_intervals() {
    let mut file = NamedTempFile::new().expect("temp file");
    writeln!(file, "# only a comment").unwrap();
    file.flush().unwrap();
    let err =
        load_regional_intervals(file.path().to_str().unwrap(), "--region").expect_err("empty file");
    assert!(err.to_string().contains("did not contain"), "{err}");
}
