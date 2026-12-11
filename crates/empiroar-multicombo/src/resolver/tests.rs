use std::collections::HashSet;

use serde_json::json;

use super::*;
use crate::test_cohort::{call_table, plan, resolve};
use crate::{ConditionWalk, MissingPolicy};

fn single_term_combos(variants: &[&str]) -> String {
    variants
        .iter()
        .enumerate()
        .map(|(i, variant)| {
            json!({"type": "multicombo", "name": format!("c{i}"), "default_value": 0,
                   "conditions": [{"output_value": 1, "variant_calls": [{"variant": variant, "call": 2}]}]})
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn dataset(ids: &[&str]) -> HashSet<String> {
    ids.iter().map(|id| id.to_string()).collect()
}

fn matched(resolution: &Resolution, variant: &str) -> VariantMatch {
    resolution
        .match_of(&VariantKey::parse(variant).unwrap())
        .cloned()
        .unwrap()
}

const SPEC: [&str; 5] = [
    "chr1:100:A:G",
    "chr1:200:C:T",
    "chr1:300:A:T",
    "chr1:400:G:C",
    "chr1:500:A:C",
];
const DATASET: [&str; 5] = [
    "chr1:100:A:G",
    "chr1:200:T:C",
    "chr1:300:T:A",
    "chr1:500:A:C",
    "chr1:500:C:A",
];

#[test]
fn classifies_exact_swapped_and_absent_terms() {
    let resolver = VariantResolver::new(OrientationPolicy::RemapSwapped);
    let plan = plan(&single_term_combos(&SPEC), OrientationPolicy::RemapSwapped);
    let resolution = resolver.resolve(&plan, &dataset(&DATASET));
    let exact = |id: &str| TermMatch::Exact(id.to_string());
    let swapped = |id: &str| TermMatch::Swapped(id.to_string());

    assert_eq!(
        matched(&resolution, "chr1:100:A:G").term,
        exact("chr1:100:A:G")
    );
    assert_eq!(
        matched(&resolution, "chr1:200:C:T").term,
        swapped("chr1:200:T:C")
    );
    assert!(!matched(&resolution, "chr1:200:C:T").palindromic_swap);
    let palindrome = matched(&resolution, "chr1:300:A:T");
    assert_eq!(palindrome.term, swapped("chr1:300:T:A"));
    assert!(palindrome.palindromic_swap);
    assert_eq!(matched(&resolution, "chr1:400:G:C").term, TermMatch::Absent);
    let both = matched(&resolution, "chr1:500:A:C");
    assert_eq!(both.term, exact("chr1:500:A:C"));
    assert!(both.swap_ambiguous);
}

#[test]
fn lists_swapped_and_palindromic_terms_per_combo() {
    let combo = json!({"type": "multicombo", "name": "all", "default_value": 0,
        "conditions": [{"output_value": 1, "variant_calls": SPEC.iter()
            .map(|variant| json!({"variant": variant, "call": 2}))
            .collect::<Vec<_>>()}]})
    .to_string();
    let plan = plan(&combo, OrientationPolicy::RemapSwapped);
    let remap = VariantResolver::new(OrientationPolicy::RemapSwapped);
    let exact = VariantResolver::new(OrientationPolicy::ExactOnly);
    let combo = &plan.combos()[0];

    let swaps = remap.resolve(&plan, &dataset(&DATASET)).swaps_in(combo);
    let swap = |variant: &str, dataset_id: &str, palindromic| SwappedTerm {
        variant: variant.to_owned(),
        dataset_id: dataset_id.to_owned(),
        palindromic,
    };
    assert_eq!(
        swaps,
        [
            swap("chr1:200:C:T", "chr1:200:T:C", false),
            swap("chr1:300:A:T", "chr1:300:T:A", true),
        ]
    );
    assert!(exact
        .resolve(&plan, &dataset(&DATASET))
        .swaps_in(combo)
        .is_empty());
}

#[test]
fn an_x_term_does_not_bind_a_pseudoautosomal_row() {
    let resolver = VariantResolver::new(OrientationPolicy::RemapSwapped);
    let plan = plan(
        &single_term_combos(&["chrX:100:A:G"]),
        OrientationPolicy::RemapSwapped,
    );
    for stored in ["chrXY:100:A:G", "25:100:A:G", "XY:100:G:A", "chr25:100:G:A"] {
        let resolution = resolver.resolve(&plan, &dataset(&[stored]));
        assert_eq!(
            matched(&resolution, "chrX:100:A:G").term,
            TermMatch::Absent,
            "{stored} is a pseudo-autosomal row, not chrX"
        );
    }
}

#[test]
fn matches_the_datasets_own_chromosome_spelling() {
    let resolver = VariantResolver::new(OrientationPolicy::RemapSwapped);
    let plan = plan(
        &single_term_combos(&["chr1:600:A:G", "1:700:A:G"]),
        OrientationPolicy::RemapSwapped,
    );
    let resolution = resolver.resolve(&plan, &dataset(&["1:600:A:G", "chr1:700:G:A"]));
    assert_eq!(
        matched(&resolution, "chr1:600:A:G").term,
        TermMatch::Exact("1:600:A:G".into())
    );
    assert_eq!(
        matched(&resolution, "chr1:700:A:G").term,
        TermMatch::Swapped("chr1:700:G:A".into())
    );
}

#[test]
fn exact_only_policy_treats_swapped_rows_as_absent() {
    let resolver = VariantResolver::new(OrientationPolicy::ExactOnly);
    let plan = plan(&single_term_combos(&SPEC), OrientationPolicy::ExactOnly);
    let resolution = resolver.resolve(&plan, &dataset(&DATASET));
    assert_eq!(matched(&resolution, "chr1:200:C:T").term, TermMatch::Absent);
    assert!(!matched(&resolution, "chr1:500:A:C").swap_ambiguous);
}

/// The spec asks for ALT=G hom; the dataset stores G as REF, so its hom-ref
/// samples are the matches.
#[test]
fn swapped_terms_bind_with_mirrored_calls() {
    let jsonl = single_term_combos(&["chr1:100:A:G"]);
    let table = call_table(&[("chr1:100:G:A", &[Some(0), Some(1), Some(2), None])]);
    let plan = plan(&jsonl, OrientationPolicy::RemapSwapped);
    let resolution = resolve(&plan, &table, OrientationPolicy::RemapSwapped);
    let bound = resolution.bind(&plan.combos()[0], &table).unwrap();
    let values = ConditionWalk::new(MissingPolicy::NullIfAmbiguous)
        .evaluate(&bound)
        .values();
    assert_eq!(values, [Some(1), Some(0), Some(0), None]);
}

#[test]
fn absent_variant_skips_the_combo() {
    let jsonl = single_term_combos(&["chr1:100:A:G"]);
    let table = call_table(&[("chr1:100:G:A", &[Some(0)])]);
    let plan = plan(&jsonl, OrientationPolicy::ExactOnly);
    let resolution = resolve(&plan, &table, OrientationPolicy::ExactOnly);
    let skipped = resolution.bind(&plan.combos()[0], &table).unwrap_err();
    assert_eq!(
        skipped,
        SkipReason::AbsentVariant {
            variants: vec!["chr1:100:A:G".to_string()]
        }
    );
    assert_eq!(skipped.code(), "absent_variant");
}

/// A split triallelic site: the spec's A:G is stored only as G:A, beside
/// G:T. Its REF homs are not the spec's ALT homs, so it is not remapped.
#[test]
fn a_swapped_term_at_a_multiallelic_site_skips_the_combo() {
    let jsonl = single_term_combos(&["chr1:100:A:G", "chr1:200:A:G"]);
    let table = call_table(&[
        ("chr1:100:G:A", &[Some(0), Some(1)]),
        ("chr1:100:G:T", &[Some(1), Some(0)]),
        ("chr1:200:A:G", &[Some(2), Some(1)]),
        ("chr1:200:A:T", &[Some(0), Some(1)]),
    ]);
    let plan = plan(&jsonl, OrientationPolicy::RemapSwapped);
    let resolution = resolve(&plan, &table, OrientationPolicy::RemapSwapped);

    assert_eq!(
        matched(&resolution, "chr1:100:A:G").term,
        TermMatch::MultiallelicSwap {
            id: "chr1:100:G:A".to_owned(),
            others: vec!["chr1:100:G:T".to_owned()],
        }
    );
    let skipped = resolution.bind(&plan.combos()[0], &table).unwrap_err();
    assert_eq!(skipped.code(), "multiallelic_swap");
    assert_eq!(
        skipped.to_string(),
        "REF/ALT swap at a multiallelic site, where mirrored calls would be wrong: \
         chr1:100:A:G is stored as chr1:100:G:A beside chr1:100:G:T, a split multiallelic site, \
         so its G count cannot be read from one stored row: carriers of the other ALTs are in \
         the other rows. Express the term over the site's stored rows, for example G count 2 as \
         chr1:100:G:A call 0 AND chr1:100:G:T call 0, with the matching conditions for 1 and 0"
    );

    assert_eq!(
        matched(&resolution, "chr1:200:A:G").term,
        TermMatch::Exact("chr1:200:A:G".to_owned()),
        "an exact split row's ALT count is right as stored"
    );
    assert!(resolution.bind(&plan.combos()[1], &table).is_ok());
}

#[test]
fn swapped_sites_list_only_swapped_matches() {
    let plan = plan(&single_term_combos(&SPEC), OrientationPolicy::RemapSwapped);
    let resolution =
        VariantResolver::new(OrientationPolicy::RemapSwapped).resolve(&plan, &dataset(&DATASET));
    assert_eq!(
        resolution.swapped_sites().into_iter().collect::<Vec<_>>(),
        [("chr1", 200), ("chr1", 300)]
    );
}
