use serde_json::{json, Value};

use super::*;

const ISSUE_41: &str = r#"{"type": "multicombo", "name": "PCSK9_compound_het", "default_value": 0, "output_type": "int", "conditions": [{"output_value": 2, "variant_calls": [{"variant": "chr1:55039874:G:A", "call": 1}, {"variant": "chr1:55039980:C:T", "call": 1}]}, {"output_value": 1, "variant_calls": [{"variant": "chr1:55039874:G:A", "call": 1}]}]}"#;

fn line(name: &str, conditions: Value) -> String {
    json!({"type": "multicombo", "name": name, "default_value": 0, "conditions": conditions})
        .to_string()
}

fn one_term(variant: &str, call: Value) -> Value {
    json!([{"output_value": 1, "variant_calls": [{"variant": variant, "call": call}]}])
}

fn parse(text: &str) -> Result<Vec<Combo>, SpecError> {
    ComboSpec::from_jsonl(text.as_bytes()).map(ComboSpec::into_combos)
}

fn error(text: &str) -> (usize, String) {
    match parse(text).unwrap_err() {
        SpecError::Line { line, message } => (line, message),
        SpecError::Empty => panic!("expected a line error"),
    }
}

#[test]
fn parses_the_issue_41_example() {
    let combos = parse(ISSUE_41).unwrap();
    let combo = &combos[0];
    assert_eq!(combo.entity_id(), "combo:PCSK9_compound_het");
    assert_eq!(combo.default_value(), ComboValue::new(0));
    assert_eq!(combo.conditions().len(), 2);
    assert_eq!(combo.referenced().len(), 2);
    assert!(combo.dropped_conditions().is_empty());
}

#[test]
fn unknown_key_is_refused_with_its_line_number() {
    let typo = ISSUE_41.replace("\"output_value\": 2", "\"output_values\": 2");
    let (line, message) = error(&format!("{ISSUE_41}\n\n{typo}"));
    assert_eq!(line, 3);
    assert!(
        message.starts_with(
            "unknown field `output_values`, expected `output_value` or `variant_calls` (column"
        ),
        "{message}"
    );
    assert!(!message.contains("line 1"), "{message}");
}

#[test]
fn missing_default_value_is_refused_and_null_is_allowed() {
    let missing = ISSUE_41.replace("\"default_value\": 0, ", "");
    let (line, message) = error(&missing);
    assert_eq!(line, 1);
    assert!(message.contains("no default_value"), "{message}");
    assert!(message.contains("\"default_value\": 0"), "{message}");

    let null = ISSUE_41.replace("\"default_value\": 0", "\"default_value\": null");
    assert_eq!(parse(&null).unwrap()[0].default_value(), None);
}

#[test]
fn refuses_out_of_domain_fields() {
    let cases = [
        (
            ISSUE_41.replace("\"default_value\": 0", "\"default_value\": 3"),
            "default_value must be",
        ),
        (
            ISSUE_41.replace("\"output_value\": 2", "\"output_value\": 3"),
            "output_value must be 0, 1 or 2",
        ),
        (
            ISSUE_41.replace("\"output_value\": 2", "\"output_value\": 1.5"),
            "output_value must be",
        ),
        (
            ISSUE_41.replace("\"int\"", "\"float\""),
            "output_type \"float\" is not supported",
        ),
        (
            ISSUE_41.replace("\"multicombo\"", "\"burden\""),
            "type must be \"multicombo\"",
        ),
        (
            ISSUE_41.replace("\"output_type\": \"int\"", "\"phased\": true"),
            "phased: true is not supported",
        ),
        (
            ISSUE_41.replace("PCSK9_compound_het", "PCSK9 het"),
            "only letters, digits",
        ),
        (line("empty", json!([])), "has no conditions"),
        (
            line(
                "no_terms",
                json!([{"output_value": 1, "variant_calls": []}]),
            ),
            "has no variant_calls",
        ),
        (
            line("rsid", one_term("rs12345", json!(1))),
            "RSIDs are not supported",
        ),
        (
            line("bad_call", one_term("chr1:1:A:G", json!(3))),
            "call for chr1:1:A:G must be",
        ),
        (
            line("empty_call", one_term("chr1:1:A:G", json!([]))),
            "non-empty array",
        ),
    ];
    for (text, expected) in cases {
        let (line, message) = error(&text);
        assert_eq!(line, 1);
        assert!(
            message.contains(expected),
            "{expected:?} not in {message:?}"
        );
    }
}

#[test]
fn malformed_alleles_are_refused_with_their_line_number() {
    for (variant, expected) in [
        ("chr1:1:a:g", "write them in uppercase: \"chr1:1:A:G\""),
        ("chr1:1:A:G:C", "has 5 ':'-separated fields"),
        ("chr1:1:A:G ", "contains whitespace"),
    ] {
        let bad = line("bad_allele", one_term(variant, json!(1)));
        let (line, message) = error(&format!("{ISSUE_41}\n{bad}"));
        assert_eq!(line, 2, "{message}");
        assert!(message.contains(expected), "{message}");
    }
}

#[test]
fn contradictory_terms_are_refused() {
    let text = line(
        "contradiction",
        json!([{"output_value": 2, "variant_calls": [
            {"variant": "chr1:1:A:G", "call": 1},
            {"variant": "1:1:A:G", "call": [0, 2]}]}]),
    );
    let (_, message) = error(&text);
    assert!(
        message.contains("condition 1 requires chr1:1:A:G to be 1 and also [0, 2]"),
        "{message}"
    );
}

#[test]
fn one_site_in_both_orientations_is_refused_with_the_mirrored_call() {
    let both = line(
        "both",
        json!([{"output_value": 2, "variant_calls": [
            {"variant": "chr1:1:A:G", "call": 1},
            {"variant": "1:1:G:A", "call": 0}]}]),
    );
    let (line, message) = error(&format!("{ISSUE_41}\n{both}"));
    assert_eq!(line, 2);
    assert!(
        message.contains(
            "condition 1 names chr1:1:A:G and chr1:1:G:A, the same site written in both \
             orientations"
        ),
        "{message}"
    );
    assert!(
        message.contains("chr1:1:G:A with call 0 as chr1:1:A:G with call 2"),
        "{message}"
    );

    let across = json!({"type": "multicombo", "name": "across", "default_value": 0, "conditions": [
        {"output_value": 1, "variant_calls": [{"variant": "chr1:1:A:G", "call": 1}]},
        {"output_value": 2, "variant_calls": [{"variant": "chr1:1:G:A", "call": 0}]}]});
    assert!(
        parse(&across.to_string()).is_ok(),
        "separate conditions may differ"
    );
}

#[test]
fn call_sets_on_one_variant_merge_into_their_intersection() {
    let text = line(
        "carrier_het",
        json!([{"output_value": 1, "variant_calls": [
            {"variant": "chr1:1:A:G", "call": [1, 2]},
            {"variant": "chr1:1:A:G", "call": [0, 1]}]}]),
    );
    let combos = parse(&text).unwrap();
    let terms = &combos[0].conditions()[0].terms;
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].calls, CallSet::from_calls([1]).unwrap());
}

#[test]
fn full_call_set_is_refused_in_any_spelling() {
    for call in [json!([0, 1, 2]), json!([2, 0, 1]), json!([0, 1, 1, 2])] {
        let full = line("always", one_term("1:1:A:G", call));
        let (line, message) = error(&format!("{ISSUE_41}\n{full}"));
        assert_eq!(line, 2);
        assert!(
            message.starts_with("combo \"always\": condition 1: call [0, 1, 2] for 1:1:A:G"),
            "{message}"
        );
        assert!(message.contains("always true; remove it"), "{message}");
    }
}

#[test]
fn duplicate_names_cite_both_lines() {
    let (line, message) = error(&format!("{ISSUE_41}\n{ISSUE_41}"));
    assert_eq!(line, 2);
    assert!(message.contains("already defined on line 1"), "{message}");
}

#[test]
fn blank_file_is_refused() {
    assert_eq!(parse("\n  \n").unwrap_err(), SpecError::Empty);
}

/// The canvas's "Shadowed condition": the issue example with its conditions
/// swapped. Condition 1 matches every sample condition 2 could.
#[test]
fn shadowed_condition_is_dropped_and_recorded() {
    let text = line(
        "swapped_priority",
        json!([
            {"output_value": 1, "variant_calls": [{"variant": "chr1:55039874:G:A", "call": 1}]},
            {"output_value": 2, "variant_calls": [
                {"variant": "chr1:55039874:G:A", "call": 1},
                {"variant": "chr1:55039980:C:T", "call": 1}]},
            {"output_value": 2, "variant_calls": [{"variant": "chr1:55039980:C:T", "call": 2}]},
            {"output_value": 0, "variant_calls": [{"variant": "chr1:55039874:G:A", "call": [1, 2]}]},
            {"output_value": 0, "variant_calls": [{"variant": "chr1:55039980:C:T", "call": 2}, {"variant": "chr1:55039874:G:A", "call": 2}]}
        ]),
    );
    let combo = &parse(&text).unwrap()[0];
    assert_eq!(
        combo.dropped_conditions(),
        [
            DroppedCondition {
                condition: 2,
                shadowed_by: 1
            },
            DroppedCondition {
                condition: 5,
                shadowed_by: 3
            },
        ]
    );
    assert_eq!(combo.conditions().len(), 3);
    assert_eq!(
        combo.referenced().len(),
        2,
        "dropped conditions still count as referenced"
    );
}
