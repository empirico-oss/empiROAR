use serde_json::{json, Value};

use crate::test_cohort::{call_table, evaluate, Geno};
use crate::{CallTable, MissingPolicy, ValueCounts};

const A: &str = "chr1:55039874:G:A";
const B: &str = "chr1:55039980:C:T";
const C: &str = "chr7:117559590:ATCT:A";
const N: Geno = None;

/// The canvas's worked cohort, S1..S8.
fn canvas_cohort() -> CallTable {
    call_table(&[
        (
            A,
            &[
                Some(1),
                Some(1),
                Some(0),
                Some(2),
                Some(1),
                N,
                Some(0),
                Some(1),
            ],
        ),
        (
            B,
            &[
                Some(1),
                Some(0),
                Some(0),
                Some(0),
                N,
                Some(1),
                Some(1),
                Some(1),
            ],
        ),
        (
            C,
            &[
                Some(0),
                Some(0),
                Some(0),
                Some(1),
                Some(0),
                Some(2),
                Some(1),
                N,
            ],
        ),
    ])
}

fn combo(default: Value, conditions: Value) -> String {
    json!({"type": "multicombo", "name": "c", "default_value": default, "conditions": conditions})
        .to_string()
}

fn cond(value: u8, terms: &[(&str, Value)]) -> Value {
    let calls: Vec<Value> = terms
        .iter()
        .map(|(variant, call)| json!({"variant": variant, "call": call}))
        .collect();
    json!({"output_value": value, "variant_calls": calls})
}

fn values(jsonl: &str, table: &CallTable, policy: MissingPolicy) -> Vec<Geno> {
    evaluate(jsonl, table, policy).remove(0)
}

fn compound_het() -> String {
    combo(
        json!(0),
        json!([
            cond(2, &[(A, json!(1)), (B, json!(1))]),
            cond(1, &[(A, json!(1))])
        ]),
    )
}

#[test]
fn issue_41_example() {
    let table = call_table(&[
        (A, &[Some(1), Some(1), Some(0)]),
        (B, &[Some(1), Some(0), Some(0)]),
    ]);
    for policy in [
        MissingPolicy::NullIfAmbiguous,
        MissingPolicy::DefaultIfAnyMissing,
    ] {
        assert_eq!(
            values(&compound_het(), &table, policy),
            [Some(2), Some(1), Some(0)]
        );
    }
}

/// S5 is a known het at A with B missing: 2 or 1, so null; Glow parity gives 0.
#[test]
fn compound_het_under_both_policies() {
    let table = canvas_cohort();
    let s = Some;
    assert_eq!(
        values(&compound_het(), &table, MissingPolicy::NullIfAmbiguous),
        [s(2), s(1), s(0), s(0), N, N, s(0), s(2)]
    );
    assert_eq!(
        values(&compound_het(), &table, MissingPolicy::DefaultIfAnyMissing),
        [s(2), s(1), s(0), s(0), s(0), s(0), s(0), s(2)]
    );
}

/// S6 has A missing and B=1: every condition it could match gives 1.
#[test]
fn carrier_of_either_keeps_s6_as_a_carrier() {
    let either = combo(
        json!(0),
        json!([
            cond(1, &[(A, json!(1))]),
            cond(1, &[(A, json!(2))]),
            cond(1, &[(B, json!(1))]),
            cond(1, &[(B, json!(2))]),
        ]),
    );
    let table = canvas_cohort();
    let s = Some;
    assert_eq!(
        values(&either, &table, MissingPolicy::NullIfAmbiguous),
        [s(1), s(1), s(0), s(1), s(1), s(1), s(1), s(1)]
    );
    assert_eq!(
        values(&either, &table, MissingPolicy::DefaultIfAnyMissing),
        [s(1), s(1), s(0), s(1), s(0), s(0), s(1), s(1)]
    );
}

/// S6's exact value is 0, but the walk treats each condition's unknown
/// independently and nulls it: conservative, never wrong.
#[test]
fn correlated_conditions_null_s6_conservatively() {
    let correlated = combo(
        json!(0),
        json!([
            cond(0, &[(A, json!(0)), (B, json!([1, 2]))]),
            cond(1, &[(A, json!(0))])
        ]),
    );
    let s = Some;
    assert_eq!(
        values(
            &correlated,
            &canvas_cohort(),
            MissingPolicy::NullIfAmbiguous
        ),
        [s(0), s(0), s(1), s(0), s(0), N, s(0), s(0)]
    );
}

#[test]
fn null_default_nulls_unmatched_samples() {
    let explicit = combo(
        Value::Null,
        json!([
            cond(0, &[(A, json!(0)), (B, json!(0))]),
            cond(2, &[(A, json!(1)), (B, json!(1))]),
            cond(1, &[(A, json!(1)), (B, json!(0))]),
            cond(1, &[(A, json!(0)), (B, json!(1))]),
        ]),
    );
    let s = Some;
    assert_eq!(
        values(&explicit, &canvas_cohort(), MissingPolicy::NullIfAmbiguous),
        [s(2), s(1), s(0), N, N, N, s(1), s(2)]
    );
}

/// Kept, condition 2 would add candidate 2 for S6 (A missing, B=1) and null
/// it; dropped, S6's candidates are {1, 1}.
#[test]
fn shadow_pruning_removes_a_needless_null() {
    let shadowed = combo(
        json!(1),
        json!([
            cond(1, &[(A, json!([1, 2]))]),
            cond(2, &[(A, json!(1)), (B, json!(1))])
        ]),
    );
    let got = values(&shadowed, &canvas_cohort(), MissingPolicy::NullIfAmbiguous);
    assert_eq!(got[5], Some(1));
}

#[test]
fn cross_chromosome_pair() {
    let pair = combo(json!(0), json!([cond(1, &[(A, json!(1)), (C, json!(1))])]));
    let s = Some;
    assert_eq!(
        values(&pair, &canvas_cohort(), MissingPolicy::NullIfAmbiguous),
        [s(0), s(0), s(0), s(0), s(0), s(0), s(0), N]
    );
}

#[test]
fn call_sets_with_zero() {
    let wildtype = combo(json!(1), json!([cond(0, &[(A, json!(0)), (C, json!(0))])]));
    let not_hom = combo(json!(0), json!([cond(2, &[(C, json!([0, 1]))])]));
    let table = canvas_cohort();
    let s = Some;
    // S6: A missing but C=2 rules the condition out. S8: C missing but A=1 does.
    assert_eq!(
        values(&wildtype, &table, MissingPolicy::NullIfAmbiguous),
        [s(1), s(1), s(0), s(1), s(1), s(1), s(1), s(1)]
    );
    // S6: C=2 rules it out. S8: C missing, so 2 or the default 0.
    assert_eq!(
        values(&not_hom, &table, MissingPolicy::NullIfAmbiguous),
        [s(2), s(2), s(2), s(2), s(2), s(0), s(2), N]
    );
}

#[test]
fn row_slots_are_disjoint_and_counted() {
    let jsonl = compound_het();
    let table = canvas_cohort();
    let plan = crate::test_cohort::plan(&jsonl, crate::OrientationPolicy::RemapSwapped);
    let resolution =
        crate::test_cohort::resolve(&plan, &table, crate::OrientationPolicy::RemapSwapped);
    let bound = resolution.bind(&plan.combos()[0], &table).unwrap();
    let row = crate::ConditionWalk::new(MissingPolicy::NullIfAmbiguous).evaluate(&bound);
    let counts = row.counts();
    assert_eq!(
        counts,
        ValueCounts {
            zero: 3,
            one: 1,
            two: 2,
            null: 2
        }
    );
    assert_eq!(counts.cohort_carrier_freq(), Some(0.5));
    let genotype = row.into_genotype("combo:c".to_string());
    assert!(genotype.hets.and(&genotype.encoded_homs).is_empty());
    assert!(genotype.hets.and(&genotype.missings).is_empty());
    assert!(genotype.encoded_homs.and(&genotype.missings).is_empty());
}

/// Only call-0 terms build bitmaps that outlive their combo.
#[test]
fn only_call_0_terms_keep_unions_for_the_run() {
    let table = call_table(&[
        (A, &[Some(0), Some(1), Some(2), N]),
        (B, &[Some(1), Some(0), N, Some(2)]),
    ]);
    let combo = json!({"type": "multicombo", "name": "c", "default_value": 0, "conditions": [
        {"output_value": 2, "variant_calls": [{"variant": A, "call": [1, 2]}, {"variant": B, "call": 0}]},
        {"output_value": 1, "variant_calls": [{"variant": A, "call": [0, 1]}]}]});
    let values = evaluate(&combo.to_string(), &table, MissingPolicy::NullIfAmbiguous);
    assert_eq!(values, [vec![Some(1), Some(2), None, None]]);
    let holds = |id| table.get(id).unwrap().1.holds_unions();
    assert!(
        !holds(A),
        "a carrier term builds nothing that outlives the combo"
    );
    assert!(holds(B), "a call-0 term caches its union for the run");
}

#[test]
fn missing_policy_parses_its_own_spelling() {
    for policy in MissingPolicy::ALL {
        assert_eq!(policy.to_string().parse::<MissingPolicy>(), Ok(policy));
    }
    assert_eq!(
        "null_if_ambiguous".parse::<MissingPolicy>(),
        Err(
            "unknown missing policy 'null_if_ambiguous'; expected 'null-if-ambiguous' or \
             'default-if-any-missing'"
                .to_string()
        )
    );
}
