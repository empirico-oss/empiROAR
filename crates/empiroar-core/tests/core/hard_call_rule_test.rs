//! The hard-call rule: the user's choice, the rule a format resolves it to, the
//! refusal text, and the two per-sample kernels.
//!
//! The refusal text is asserted verbatim because it is the user-facing
//! contract; every format prints this one copy.

use empiroar_core::genotype_calling::HardCall;
use empiroar_core::hard_call_rule::{
    expected_alt_copies, nearest_dosage, resolve_hard_call_rule, DosageEvidence, DosageWindows,
    HardCallChoice, HardCallRule, HardCallRuleError, HardCallRuleName, RuleSupport, SourceField,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn next_up(value: f32) -> f32 {
    f32::from_bits(value.to_bits() + 1)
}

fn next_down(value: f32) -> f32 {
    f32::from_bits(value.to_bits() - 1)
}

const fn probability(min_probability: f32) -> HardCallChoice {
    HardCallChoice::Probability { min_probability }
}

const fn dosage(max_dosage_distance: f32) -> HardCallChoice {
    HardCallChoice::Dosage {
        max_dosage_distance,
    }
}

// ------------------------------------------------------------- nearest dosage

/// At t = 0.5 the three windows tile [0, 2] with het winning both shared edges,
/// which is the old two-edge band at 0.5 / 1.5. Tiling means every in-range
/// dosage is called, so a half-unit dosage cohort has no uncertain-call
/// missingness by construction, unlike one called by a probability floor.
#[test]
fn a_half_unit_distance_tiles_the_dosage_range_with_het_winning_both_edges() {
    let windows = DosageWindows::new(0.5);
    let table = [
        (0.0, HardCall::HomRef),
        (0.499_999, HardCall::HomRef),
        (0.5, HardCall::Het),
        (1.0, HardCall::Het),
        (1.5, HardCall::Het),
        (1.500_001, HardCall::HomAlt),
        (2.0, HardCall::HomAlt),
        (f32::NAN, HardCall::Missing),
        (f32::INFINITY, HardCall::Missing),
        (f32::NEG_INFINITY, HardCall::Missing),
        (-0.001, HardCall::Missing),
        (2.001, HardCall::Missing),
    ];
    for (dosage, expected) in table {
        assert_eq!(
            nearest_dosage(dosage, &windows),
            expected,
            "dosage {dosage}"
        );
    }
    for step in 0..=2000 {
        let dosage = step as f32 / 1000.0;
        assert_ne!(
            nearest_dosage(dosage, &windows),
            HardCall::Missing,
            "dosage {dosage} must be called"
        );
    }
}

#[test]
fn a_tenth_unit_distance_calls_inside_each_closed_window_and_misses_just_past_it() {
    let windows = DosageWindows::new(0.1);
    let table = [
        (0.0, HardCall::HomRef),
        (0.1, HardCall::HomRef),
        (next_up(0.1), HardCall::Missing),
        (next_down(0.9), HardCall::Missing),
        (0.9, HardCall::Het),
        (1.0, HardCall::Het),
        (1.1, HardCall::Het),
        (next_up(1.1), HardCall::Missing),
        (next_down(1.9), HardCall::Missing),
        (1.9, HardCall::HomAlt),
        (2.0, HardCall::HomAlt),
        (0.5, HardCall::Missing),
        (1.5, HardCall::Missing),
    ];
    for (dosage, expected) in table {
        assert_eq!(
            nearest_dosage(dosage, &windows),
            expected,
            "dosage {dosage}"
        );
    }
}

#[test]
fn a_zero_distance_calls_only_whole_dosages() {
    let windows = DosageWindows::new(0.0);
    assert_eq!(nearest_dosage(0.0, &windows), HardCall::HomRef);
    assert_eq!(nearest_dosage(1.0, &windows), HardCall::Het);
    assert_eq!(nearest_dosage(2.0, &windows), HardCall::HomAlt);
    assert_eq!(nearest_dosage(next_up(0.0), &windows), HardCall::Missing);
    assert_eq!(nearest_dosage(next_down(1.0), &windows), HardCall::Missing);
}

// ------------------------------------------------------- expected alt copies

#[test]
fn the_expected_dosage_weights_each_genotype_by_its_alt_copies() {
    let dosage = expected_alt_copies(&[Some(0.25), Some(0.5), Some(0.25)], &[0, 1, 2]);
    assert_eq!(dosage, 1.0);
}

#[test]
fn absent_probabilities_contribute_nothing() {
    let dosage = expected_alt_copies(&[None, Some(0.5), Some(0.5)], &[0, 1, 2]);
    assert_eq!(dosage, 1.5);
    assert_eq!(expected_alt_copies(&[None, None, None], &[0, 1, 2]), 0.0);
}

/// f32 addition is not associative, so the sum must accumulate in index order.
/// These terms give a different f32 when summed in reverse.
#[test]
fn the_sum_accumulates_in_index_order() {
    let probabilities = [Some(0.1f32), Some(0.2f32), Some(0.35f32)];
    let copies = [1u8, 1, 1];
    let mut forward = 0.0f32;
    forward += 0.1f32;
    forward += 0.2f32;
    forward += 0.35f32;
    let mut reverse = 0.0f32;
    reverse += 0.35f32;
    reverse += 0.2f32;
    reverse += 0.1f32;
    assert_ne!(forward, reverse, "the fixture must be order-sensitive");
    assert_eq!(
        expected_alt_copies(&probabilities, &copies).to_bits(),
        forward.to_bits()
    );
}

/// The indexed loop BGEN's dosage band runs, kept as the reference the kernel
/// must reproduce.
fn indexed_alt_copies(probabilities: &[Option<f32>], copies: &[u8]) -> f32 {
    let mut dosage = 0.0f32;
    for (index, probability) in probabilities.iter().enumerate() {
        if let Some(probability) = probability {
            dosage += probability * copies[index] as f32;
        }
    }
    dosage
}

#[test]
fn the_kernel_matches_the_indexed_loop_bit_for_bit() {
    let fixed: [(&[Option<f32>], &[u8]); 4] = [
        (&[Some(0.25), Some(0.5), Some(0.25)], &[0, 1, 2]),
        (&[None, Some(0.5), Some(0.5)], &[0, 1, 2]),
        (&[None, None, None], &[0, 1, 2]),
        (&[Some(0.1), Some(0.2), Some(0.35)], &[1, 1, 1]),
    ];
    for (probabilities, copies) in fixed {
        assert_eq!(
            expected_alt_copies(probabilities, copies).to_bits(),
            indexed_alt_copies(probabilities, copies).to_bits(),
            "{probabilities:?} x {copies:?}"
        );
    }

    let mut rng = StdRng::seed_from_u64(0x1183);
    for _ in 0..100_000 {
        let genotypes = rng.gen_range(1..=15);
        let probabilities: Vec<Option<f32>> = (0..genotypes)
            .map(|_| rng.gen_bool(0.9).then(|| rng.gen::<f32>()))
            .collect();
        let copies: Vec<u8> = (0..genotypes).map(|_| rng.gen_range(0..=4)).collect();
        assert_eq!(
            expected_alt_copies(&probabilities, &copies).to_bits(),
            indexed_alt_copies(&probabilities, &copies).to_bits(),
            "{probabilities:?} x {copies:?}"
        );
    }
}

/// The sum stops at the shorter slice instead of panicking.
#[test]
fn a_length_mismatch_sums_the_common_prefix() {
    let probabilities = [Some(0.25), Some(0.5), Some(0.25)];
    assert_eq!(expected_alt_copies(&probabilities, &[0, 1]), 0.5);
    assert_eq!(expected_alt_copies(&probabilities[..1], &[2, 1, 2]), 0.5);
    assert_eq!(expected_alt_copies(&probabilities, &[]), 0.0);
    assert_eq!(expected_alt_copies(&[], &[0, 1, 2]), 0.0);
}

// ------------------------------------------------------------------- choice

#[test]
fn a_rule_without_its_threshold_takes_the_default() {
    assert_eq!(
        HardCallChoice::from_parts(HardCallRuleName::Probability, None, None).unwrap(),
        probability(0.9)
    );
    assert_eq!(
        HardCallChoice::from_parts(HardCallRuleName::Dosage, None, None).unwrap(),
        dosage(0.1)
    );
    assert_eq!(
        HardCallChoice::from_parts(HardCallRuleName::File, None, None).unwrap(),
        HardCallChoice::File
    );
}

#[test]
fn a_given_threshold_is_used_by_its_rule() {
    assert_eq!(
        HardCallChoice::from_parts(HardCallRuleName::Probability, Some(0.95), None).unwrap(),
        probability(0.95)
    );
    assert_eq!(
        HardCallChoice::from_parts(HardCallRuleName::Dosage, None, Some(0.5)).unwrap(),
        dosage(0.5)
    );
}

#[test]
fn a_threshold_given_with_a_rule_that_does_not_use_it_is_refused() {
    let cases = [
        (
            HardCallRuleName::File,
            Some(0.9),
            None,
            "--hard-call-min-probability applies only to --hard-calls probability, \
             not --hard-calls file",
        ),
        (
            HardCallRuleName::File,
            None,
            Some(0.1),
            "--hard-call-max-dosage-distance applies only to --hard-calls dosage, \
             not --hard-calls file",
        ),
        (
            HardCallRuleName::Probability,
            None,
            Some(0.1),
            "--hard-call-max-dosage-distance applies only to --hard-calls dosage, \
             not --hard-calls probability",
        ),
        (
            HardCallRuleName::Dosage,
            Some(0.9),
            None,
            "--hard-call-min-probability applies only to --hard-calls probability, \
             not --hard-calls dosage",
        ),
    ];
    for (name, min_probability, max_dosage_distance, expected) in cases {
        let err = HardCallChoice::from_parts(name, min_probability, max_dosage_distance)
            .expect_err("a threshold the rule does not use");
        assert_eq!(err.to_string(), expected);
    }
}

#[test]
fn a_threshold_outside_its_range_is_refused() {
    let cases = [
        (
            HardCallRuleName::Probability,
            Some(1.5),
            None,
            "--hard-call-min-probability must be between 0 and 1, got 1.5",
        ),
        (
            HardCallRuleName::Probability,
            Some(-0.1),
            None,
            "--hard-call-min-probability must be between 0 and 1, got -0.1",
        ),
        (
            HardCallRuleName::Probability,
            Some(f64::NAN),
            None,
            "--hard-call-min-probability must be between 0 and 1, got NaN",
        ),
        (
            HardCallRuleName::Dosage,
            None,
            Some(0.6),
            "--hard-call-max-dosage-distance must be between 0 and 0.5, got 0.6",
        ),
        (
            HardCallRuleName::Dosage,
            None,
            Some(-0.01),
            "--hard-call-max-dosage-distance must be between 0 and 0.5, got -0.01",
        ),
    ];
    for (name, min_probability, max_dosage_distance, expected) in cases {
        let err = HardCallChoice::from_parts(name, min_probability, max_dosage_distance)
            .expect_err("out of range");
        assert_eq!(err.to_string(), expected);
    }
}

#[test]
fn the_range_edges_are_accepted() {
    let cases = [
        (
            HardCallRuleName::Probability,
            0.0,
            r#"{"rule":"probability","min_probability":0.0}"#,
        ),
        (
            HardCallRuleName::Probability,
            1.0,
            r#"{"rule":"probability","min_probability":1.0}"#,
        ),
        (
            HardCallRuleName::Dosage,
            0.0,
            r#"{"rule":"dosage","max_dosage_distance":0.0}"#,
        ),
        (
            HardCallRuleName::Dosage,
            0.5,
            r#"{"rule":"dosage","max_dosage_distance":0.5}"#,
        ),
    ];
    for (name, value, json) in cases {
        let choice = from_flag(name, value).unwrap();
        assert_eq!(serde_json::to_string(&choice).unwrap(), json);
    }
}

/// `from_parts` with `value` on the flag `name` uses.
fn from_flag(name: HardCallRuleName, value: f64) -> Result<HardCallChoice, HardCallRuleError> {
    match name {
        HardCallRuleName::Probability => HardCallChoice::from_parts(name, Some(value), None),
        _ => HardCallChoice::from_parts(name, None, Some(value)),
    }
}

/// The range is checked on the value as given, before any rounding, so a value
/// a hair outside it is refused by name with that value rather than rounded
/// onto an edge.
#[test]
fn a_flag_value_is_range_checked_as_given() {
    let cases = [
        (
            HardCallRuleName::Dosage,
            -0.000_000_4,
            "--hard-call-max-dosage-distance must be between 0 and 0.5, got -0.0000004",
        ),
        (
            HardCallRuleName::Dosage,
            0.500_000_4,
            "--hard-call-max-dosage-distance must be between 0 and 0.5, got 0.5000004",
        ),
        (
            HardCallRuleName::Dosage,
            f64::NAN,
            "--hard-call-max-dosage-distance must be between 0 and 0.5, got NaN",
        ),
        (
            HardCallRuleName::Dosage,
            f64::INFINITY,
            "--hard-call-max-dosage-distance must be between 0 and 0.5, got inf",
        ),
        (
            HardCallRuleName::Probability,
            -0.000_000_4,
            "--hard-call-min-probability must be between 0 and 1, got -0.0000004",
        ),
        (
            HardCallRuleName::Probability,
            1.000_000_4,
            "--hard-call-min-probability must be between 0 and 1, got 1.0000004",
        ),
        (
            HardCallRuleName::Probability,
            f64::INFINITY,
            "--hard-call-min-probability must be between 0 and 1, got inf",
        ),
        (
            HardCallRuleName::Probability,
            f64::NEG_INFINITY,
            "--hard-call-min-probability must be between 0 and 1, got -inf",
        ),
    ];
    for (name, value, expected) in cases {
        let err = from_flag(name, value).expect_err("outside the range as given");
        assert_eq!(err.to_string(), expected);
    }
}

/// Rounding an in-range value to six decimals cannot leave the range: both
/// edges are six-decimal values exactly representable in f32, and rounding to
/// six decimals and then to the nearest f32 are each monotone and fix them.
#[test]
fn an_accepted_flag_value_rounds_within_the_range() {
    let next_up = |value: f64| f64::from_bits(value.to_bits() + 1);
    let next_down = |value: f64| f64::from_bits(value.to_bits() - 1);
    let mut rng = StdRng::seed_from_u64(0x1184);
    for (name, max) in [
        (HardCallRuleName::Probability, 1.0f64),
        (HardCallRuleName::Dosage, 0.5f64),
    ] {
        let edges = [
            0.0,
            next_up(0.0),
            0.000_000_4,
            0.000_000_5,
            0.000_000_6,
            max - 0.000_000_6,
            max - 0.000_000_5,
            max - 0.000_000_4,
            next_down(max),
            max,
        ];
        let sweep = (0..10_000).map(|_| rng.gen_range(0.0..=max));
        for value in edges.into_iter().chain(sweep) {
            let threshold = match from_flag(name, value).expect("in range") {
                HardCallChoice::Probability { min_probability } => min_probability,
                HardCallChoice::Dosage {
                    max_dosage_distance,
                } => max_dosage_distance,
                HardCallChoice::File => unreachable!(),
            };
            assert!(
                (0.0..=max as f32).contains(&threshold) && threshold.is_sign_positive(),
                "{name} {value} held as {threshold}"
            );
        }
    }
}

/// Choices that compare equal must call identically, or a merge that accepts
/// them hides partitions called differently.
#[test]
fn choices_equal_at_six_decimals_make_the_same_calls() {
    let windows = |t: f64| match HardCallChoice::from_parts(HardCallRuleName::Dosage, None, Some(t))
        .unwrap()
    {
        HardCallChoice::Dosage {
            max_dosage_distance,
        } => DosageWindows::new(max_dosage_distance),
        other => panic!("{other:?}"),
    };
    let exact = windows(0.1);
    let seventh = windows(0.100_000_4);
    assert_eq!(exact, seventh);

    let edge = 0.100_000_2;
    assert_eq!(nearest_dosage(edge, &seventh), HardCall::Missing);
    assert_eq!(
        nearest_dosage(edge, &DosageWindows::new(0.100_000_4)),
        HardCall::HomRef,
        "the fixture must sit between the exact and the seventh-decimal edge"
    );
    for dosage in [
        0.1,
        edge,
        next_up(0.1),
        0.9,
        next_down(0.9),
        0.899_999_8,
        1.1,
        next_up(1.1),
        1.100_000_2,
        1.9,
        next_down(1.9),
        1.899_999_8,
    ] {
        assert_eq!(
            nearest_dosage(dosage, &exact),
            nearest_dosage(dosage, &seventh),
            "dosage {dosage}"
        );
    }

    let probability =
        |p: f64| HardCallChoice::from_parts(HardCallRuleName::Probability, Some(p), None).unwrap();
    assert_eq!(
        serde_json::to_string(&probability(0.9)).unwrap(),
        serde_json::to_string(&probability(0.900_000_4)).unwrap()
    );
}

#[test]
fn the_resolver_holds_a_directly_built_threshold_at_six_decimals() {
    let resolved = rule(dosage(SEVENTH_DECIMAL_DOSAGE), SourceField::Ds);
    assert_eq!(
        serde_json::to_string(&resolved).unwrap(),
        r#"{"rule":"dosage","max_dosage_distance":0.1,"field":"DS"}"#
    );
}

#[test]
fn the_fingerprint_fragment_states_the_threshold_to_six_decimals() {
    assert_eq!(HardCallChoice::File.fingerprint_fragment(), "file");
    assert_eq!(
        probability(0.9).fingerprint_fragment(),
        "probability:0.900000"
    );
    assert_eq!(dosage(0.1).fingerprint_fragment(), "dosage:0.100000");
}

#[test]
fn choices_equal_at_six_decimals_are_equal() {
    let a = dosage(0.1);
    let b = dosage(next_up(0.1));
    let c = dosage(0.1001);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_ne!(probability(0.1), a);
}

#[test]
fn a_negative_zero_threshold_is_the_zero_threshold() {
    assert_eq!(dosage(-0.0), dosage(0.0));
    assert_eq!(dosage(-0.0).fingerprint_fragment(), "dosage:0.000000");
    assert_eq!(
        probability(-0.0).fingerprint_fragment(),
        "probability:0.000000"
    );
}

#[test]
fn a_negative_zero_flag_value_is_stored_as_zero() {
    let choice = HardCallChoice::from_parts(HardCallRuleName::Dosage, None, Some(-0.0)).unwrap();
    assert_eq!(
        serde_json::to_string(&choice).unwrap(),
        r#"{"rule":"dosage","max_dosage_distance":0.0}"#
    );
    let choice =
        HardCallChoice::from_parts(HardCallRuleName::Probability, Some(-0.0), None).unwrap();
    assert_eq!(
        serde_json::to_string(&choice).unwrap(),
        r#"{"rule":"probability","min_probability":0.0}"#
    );
}

// ------------------------------------------------------------------- rule

fn rule(choice: HardCallChoice, field: SourceField) -> HardCallRule {
    resolve_hard_call_rule("input", None, &support_reading(field), Some(choice)).expect("resolves")
}

fn support_reading(field: SourceField) -> RuleSupport {
    RuleSupport {
        file: Ok(field),
        probability: Ok(field),
        dosage: Ok(field),
    }
}

#[test]
fn a_rule_serializes_with_its_threshold_and_the_field_it_read() {
    let cases = [
        (
            HardCallRule::file(SourceField::Gt),
            r#"{"rule":"file","field":"GT"}"#,
        ),
        (
            HardCallRule::file(SourceField::HardCallTrack),
            r#"{"rule":"file","field":"hard-call track"}"#,
        ),
        (
            HardCallRule::file(SourceField::Genotypes),
            r#"{"rule":"file","field":"genotypes"}"#,
        ),
        (
            mixed(HardCallChoice::File),
            r#"{"rule":"file","field":"mixed"}"#,
        ),
        (
            rule(probability(0.9), SourceField::Gp),
            r#"{"rule":"probability","min_probability":0.9,"field":"GP"}"#,
        ),
        (
            rule(probability(0.95), SourceField::Probabilities),
            r#"{"rule":"probability","min_probability":0.95,"field":"probabilities"}"#,
        ),
        (
            rule(dosage(0.1), SourceField::Ds),
            r#"{"rule":"dosage","max_dosage_distance":0.1,"field":"DS"}"#,
        ),
        (
            rule(dosage(0.5), SourceField::Gp),
            r#"{"rule":"dosage","max_dosage_distance":0.5,"field":"GP"}"#,
        ),
        (
            rule(dosage(0.1), SourceField::Probabilities),
            r#"{"rule":"dosage","max_dosage_distance":0.1,"field":"probabilities"}"#,
        ),
    ];
    for (rule, json) in cases {
        assert_eq!(serde_json::to_string(&rule).unwrap(), json);
        let back: HardCallRule = serde_json::from_str(json).unwrap();
        assert_eq!(back, rule);
        assert_eq!(
            back.choice().fingerprint_fragment(),
            rule.choice().fingerprint_fragment()
        );
    }
}

/// What `metadata.json` readers accept: `None` is refused, `Some` is the
/// recorded form it reads back as. The Python reader asserts this same matrix
/// in `test_roar_dataset_metadata.py::_READER_PARITY`; change both together.
const READER_PARITY: [(&str, Option<&str>); 28] = [
    (
        r#"{"rule":"dosage","max_dosage_distance":0.5,"field":"DS"}"#,
        Some(r#"{"rule":"dosage","max_dosage_distance":0.5,"field":"DS"}"#),
    ),
    (
        r#"{"rule":"probability","min_probability":1,"field":"GP"}"#,
        Some(r#"{"rule":"probability","min_probability":1.0,"field":"GP"}"#),
    ),
    (
        r#"{"rule":"dosage","max_dosage_distance":0.5000004,"field":"DS"}"#,
        None,
    ),
    (
        r#"{"rule":"dosage","max_dosage_distance":-0.0000004,"field":"DS"}"#,
        None,
    ),
    (
        r#"{"rule":"probability","min_probability":1.0000004,"field":"GP"}"#,
        None,
    ),
    (
        r#"{"rule":"probability","min_probability":1.5,"field":"GP"}"#,
        None,
    ),
    (
        r#"{"rule":"file","field":"GT","min_probability":0.9}"#,
        Some(r#"{"rule":"file","field":"GT"}"#),
    ),
    (
        r#"{"rule":"file","field":"genotypes","max_dosage_distance":"x"}"#,
        Some(r#"{"rule":"file","field":"genotypes"}"#),
    ),
    (
        r#"{"rule":"probability","min_probability":0.9,"max_dosage_distance":0.1,"field":"GP"}"#,
        Some(r#"{"rule":"probability","min_probability":0.9,"field":"GP"}"#),
    ),
    (
        r#"{"rule":"dosage","max_dosage_distance":0.1,"min_probability":"x","field":"DS"}"#,
        Some(r#"{"rule":"dosage","max_dosage_distance":0.1,"field":"DS"}"#),
    ),
    (
        r#"{"rule":"dosage","max_dosage_distance":0,"field":"hard-call track"}"#,
        Some(r#"{"rule":"dosage","max_dosage_distance":0.0,"field":"hard-call track"}"#),
    ),
    (
        r#"{"rule":"dosage","max_dosage_distance":0.1000004,"field":"mixed"}"#,
        Some(r#"{"rule":"dosage","max_dosage_distance":0.1,"field":"mixed"}"#),
    ),
    (
        r#"{"rule":"probability","min_probability":-0.0,"field":"probabilities"}"#,
        Some(r#"{"rule":"probability","min_probability":0.0,"field":"probabilities"}"#),
    ),
    (
        r#"{"rule":"file","field":"GT","note":1}"#,
        Some(r#"{"rule":"file","field":"GT"}"#),
    ),
    (r#"{"rule":"file","field":"FT"}"#, None),
    (r#"{"rule":"file","field":"gt"}"#, None),
    (r#"{"rule":"file","field":1}"#, None),
    (r#"{"rule":"file"}"#, None),
    (r#"{"rule":"guess","field":"GT"}"#, None),
    (
        r#"{"rule":"Dosage","max_dosage_distance":0.1,"field":"DS"}"#,
        None,
    ),
    (r#"{"field":"GT"}"#, None),
    (r#"{"rule":"probability","field":"GP"}"#, None),
    (r#"{"rule":"dosage","field":"DS"}"#, None),
    (
        r#"{"rule":"dosage","max_dosage_distance":"0.1","field":"DS"}"#,
        None,
    ),
    (
        r#"{"rule":"dosage","max_dosage_distance":null,"field":"DS"}"#,
        None,
    ),
    (
        r#"{"rule":"probability","min_probability":true,"field":"GP"}"#,
        None,
    ),
    (r#""dosage""#, None),
    (r#"[]"#, None),
];

#[test]
fn the_reader_accepts_and_refuses_the_parity_matrix() {
    for (json, expected) in READER_PARITY {
        let read = serde_json::from_str::<HardCallRule>(json).ok();
        assert_eq!(recorded(read).as_deref(), expected, "{json}");
    }
}

#[test]
fn the_summary_line_names_the_rule_the_field_and_the_threshold() {
    assert_eq!(HardCallRule::file(SourceField::Gt).to_string(), "file (GT)");
    assert_eq!(
        rule(probability(0.9), SourceField::Probabilities).to_string(),
        "probability (probabilities, min probability 0.9)"
    );
    assert_eq!(
        rule(dosage(0.1), SourceField::Ds).to_string(),
        "dosage (DS, max dosage distance 0.1)"
    );
}

#[test]
fn rules_differing_only_in_the_field_are_different() {
    assert_ne!(
        HardCallRule::file(SourceField::Genotypes),
        HardCallRule::file(SourceField::HardCallTrack)
    );
}

// --------------------------------------------------------------- read field

#[test]
fn a_rule_from_one_input_reads_its_field() {
    assert_eq!(
        HardCallRule::file(SourceField::Gt).read_field("cohort.vcf.gz"),
        Ok(SourceField::Gt)
    );
    assert_eq!(
        rule(dosage(0.1), SourceField::Ds).read_field("cohort.vcf.gz"),
        Ok(SourceField::Ds)
    );
}

#[test]
fn a_merged_rule_names_no_field_to_read() {
    let merged = mixed(dosage(0.1));
    let err = merged.read_field("chr1.bgen").unwrap_err();
    assert_eq!(
        err,
        HardCallRuleError::MergedField {
            input: "chr1.bgen".to_owned(),
            rule: merged,
        }
    );
    assert_eq!(
        err.to_string(),
        "hard-call rule dosage (mixed, max dosage distance 0.1) cannot decode chr1.bgen: it was \
         merged from data read from different source fields, so it names no field to read."
    );
    assert_eq!(
        mixed(HardCallChoice::File)
            .read_field("cohort.vcf.gz")
            .unwrap_err()
            .to_string(),
        "hard-call rule file (mixed) cannot decode cohort.vcf.gz: it was merged from data read \
         from different source fields, so it names no field to read."
    );
}

// ------------------------------------------------------------------- merge

/// Merging is the only way to make a mixed rule.
fn mixed(choice: HardCallChoice) -> HardCallRule {
    rule(choice, SourceField::Ds)
        .merged_with(rule(choice, SourceField::Gp))
        .expect("same choice")
}

/// Equal to 0.1 and to 0.9 at six decimals, different at the seventh.
const SEVENTH_DECIMAL_DOSAGE: f32 = 0.100_000_4;
const SEVENTH_DECIMAL_PROBABILITY: f32 = 0.900_000_4;

fn merge_cases() -> [HardCallRule; 15] {
    [
        HardCallRule::file(SourceField::Genotypes),
        HardCallRule::file(SourceField::HardCallTrack),
        mixed(HardCallChoice::File),
        rule(dosage(0.1), SourceField::Ds),
        rule(dosage(0.1), SourceField::Gp),
        rule(dosage(SEVENTH_DECIMAL_DOSAGE), SourceField::Ds),
        rule(dosage(SEVENTH_DECIMAL_DOSAGE), SourceField::Gp),
        mixed(dosage(0.1)),
        rule(dosage(0.2), SourceField::Ds),
        rule(dosage(0.0), SourceField::Ds),
        rule(dosage(-0.0), SourceField::Gp),
        rule(probability(0.9), SourceField::Gp),
        rule(
            probability(SEVENTH_DECIMAL_PROBABILITY),
            SourceField::Probabilities,
        ),
        rule(probability(0.8), SourceField::Gp),
        mixed(probability(0.9)),
    ]
}

/// A merge result as `metadata.json` records it.
fn recorded(merged: Option<HardCallRule>) -> Option<String> {
    merged.map(|rule| serde_json::to_string(&rule).unwrap())
}

#[test]
fn a_different_rule_or_threshold_does_not_merge() {
    let file = HardCallRule::file(SourceField::Genotypes);
    let ds = rule(dosage(0.1), SourceField::Ds);
    assert_eq!(file.merged_with(ds), None);
    assert_eq!(ds.merged_with(rule(dosage(0.2), SourceField::Ds)), None);
}

#[test]
fn a_field_only_difference_merges_to_mixed_which_absorbs_every_field() {
    let ds = rule(dosage(0.1), SourceField::Ds);
    let gp = rule(dosage(0.1), SourceField::Gp);
    let mixed = ds.merged_with(gp).expect("same choice");
    assert!(mixed.read_field("input").is_err());
    for other in [ds, gp, mixed] {
        assert_eq!(mixed.merged_with(other), Some(mixed));
    }
    assert_eq!(mixed.to_string(), "dosage (mixed, max dosage distance 0.1)");
}

/// Any order of the same partitions or inputs records the same bytes.
#[test]
fn the_merge_is_commutative_and_associative() {
    let cases = merge_cases();
    for a in cases {
        for b in cases {
            assert_eq!(
                recorded(a.merged_with(b)),
                recorded(b.merged_with(a)),
                "{a} with {b}"
            );
            for c in cases {
                assert_eq!(
                    recorded(a.merged_with(b).and_then(|ab| ab.merged_with(c))),
                    recorded(b.merged_with(c).and_then(|bc| a.merged_with(bc))),
                    "{a}, {b}, {c}"
                );
            }
        }
    }
}

#[test]
fn a_merge_records_the_canonical_threshold_in_either_order() {
    let cases = [
        (
            rule(dosage(0.1), SourceField::Ds),
            rule(dosage(SEVENTH_DECIMAL_DOSAGE), SourceField::Gp),
            r#"{"rule":"dosage","max_dosage_distance":0.1,"field":"mixed"}"#,
        ),
        (
            rule(probability(SEVENTH_DECIMAL_PROBABILITY), SourceField::Gp),
            rule(probability(0.9), SourceField::Gp),
            r#"{"rule":"probability","min_probability":0.9,"field":"GP"}"#,
        ),
        (
            rule(dosage(-0.0), SourceField::Ds),
            rule(dosage(0.0), SourceField::Ds),
            r#"{"rule":"dosage","max_dosage_distance":0.0,"field":"DS"}"#,
        ),
    ];
    for (a, b, json) in cases {
        assert_eq!(
            recorded(a.merged_with(b)).as_deref(),
            Some(json),
            "{a} with {b}"
        );
        assert_eq!(
            recorded(b.merged_with(a)).as_deref(),
            Some(json),
            "{b} with {a}"
        );
    }
}

#[test]
fn a_fresh_rule_and_a_merged_one_record_the_same_bytes() {
    for (flag, recorded_value, other) in [(-0.0, -0.0, 0.0), (0.100_000_4, 0.1, 0.100_000_4)] {
        let fresh = rule(
            HardCallChoice::from_parts(HardCallRuleName::Dosage, None, Some(flag)).unwrap(),
            SourceField::Ds,
        );
        let merged = rule(dosage(recorded_value), SourceField::Ds)
            .merged_with(rule(dosage(other), SourceField::Ds))
            .expect("same choice");
        assert_eq!(recorded(Some(fresh)), recorded(Some(merged)), "{flag}");
    }
}

// ---------------------------------------------------------------- resolver

const BGEN: RuleSupport = RuleSupport {
    file: Err("BGEN stores no hard calls"),
    probability: Ok(SourceField::Probabilities),
    dosage: Ok(SourceField::Probabilities),
};

const VCF_GT_DS_GP: RuleSupport = RuleSupport {
    file: Ok(SourceField::Gt),
    probability: Ok(SourceField::Gp),
    dosage: Ok(SourceField::Ds),
};

const VCF_GT_ONLY: RuleSupport = RuleSupport {
    file: Ok(SourceField::Gt),
    probability: Err("the header declares no FORMAT/GP"),
    dosage: Err("the header declares neither FORMAT/DS nor FORMAT/GP"),
};

const PGEN_WITH_DOSAGES: RuleSupport = RuleSupport {
    file: Ok(SourceField::HardCallTrack),
    probability: Err("PGEN stores dosages, not probabilities"),
    dosage: Err("dosage tracks are not decoded"),
};

fn bgen_evidence() -> DosageEvidence {
    DosageEvidence::new("genotype probabilities")
}

fn vcf_evidence() -> DosageEvidence {
    DosageEvidence::new("dosages (DS) and genotype probabilities (GP)")
}

fn pgen_evidence() -> DosageEvidence {
    DosageEvidence::new("dosages")
}

const PROBABILITY: HardCallChoice = probability(0.9);
const DOSAGE: HardCallChoice = dosage(0.1);

#[test]
fn an_input_without_uncertain_evidence_implies_file() {
    let resolved = resolve_hard_call_rule("cohort.vcf.gz", None, &VCF_GT_ONLY, None).unwrap();
    assert_eq!(resolved, HardCallRule::file(SourceField::Gt));
}

#[test]
fn a_chosen_rule_resolves_to_the_field_the_input_supplies_for_it() {
    let cases = [
        (
            Some(bgen_evidence()),
            BGEN,
            PROBABILITY,
            SourceField::Probabilities,
        ),
        (
            Some(bgen_evidence()),
            BGEN,
            DOSAGE,
            SourceField::Probabilities,
        ),
        (
            Some(vcf_evidence()),
            VCF_GT_DS_GP,
            HardCallChoice::File,
            SourceField::Gt,
        ),
        (
            Some(vcf_evidence()),
            VCF_GT_DS_GP,
            PROBABILITY,
            SourceField::Gp,
        ),
        (Some(vcf_evidence()), VCF_GT_DS_GP, DOSAGE, SourceField::Ds),
        (None, VCF_GT_ONLY, HardCallChoice::File, SourceField::Gt),
        (
            Some(pgen_evidence()),
            PGEN_WITH_DOSAGES,
            HardCallChoice::File,
            SourceField::HardCallTrack,
        ),
    ];
    for (evidence, support, choice, field) in cases {
        let resolved =
            resolve_hard_call_rule("input", evidence.as_ref(), &support, Some(choice)).unwrap();
        assert_eq!(resolved.choice(), choice);
        assert_eq!(resolved.read_field("input"), Ok(field));
    }
}

#[test]
fn a_rule_the_input_cannot_supply_is_refused_with_the_reason() {
    let cases = [
        (Some(bgen_evidence()), BGEN, HardCallChoice::File),
        (None, VCF_GT_ONLY, PROBABILITY),
        (None, VCF_GT_ONLY, DOSAGE),
        (Some(pgen_evidence()), PGEN_WITH_DOSAGES, PROBABILITY),
        (Some(pgen_evidence()), PGEN_WITH_DOSAGES, DOSAGE),
    ];
    for (evidence, support, choice) in cases {
        let err = resolve_hard_call_rule("input", evidence.as_ref(), &support, Some(choice))
            .expect_err("unsupported");
        assert!(
            matches!(err, HardCallRuleError::Unsupported { rule, .. } if rule == choice.name()),
            "{err:?}"
        );
    }
}

#[test]
fn an_invalid_directly_built_choice_is_refused_by_the_resolver() {
    for (choice, flag, value, max) in [
        (probability(2.0), "--hard-call-min-probability", 2.0, 1.0),
        (dosage(0.75), "--hard-call-max-dosage-distance", 0.75, 0.5),
    ] {
        let err = resolve_hard_call_rule("chr1.bgen", Some(&bgen_evidence()), &BGEN, Some(choice))
            .expect_err("out of range");
        assert_eq!(
            err,
            HardCallRuleError::ThresholdOutOfRange { flag, value, max }
        );
    }
}

#[test]
fn the_resolver_checks_a_directly_built_threshold_before_rounding_it() {
    let err = resolve_hard_call_rule(
        "chr1.bgen",
        Some(&bgen_evidence()),
        &BGEN,
        Some(dosage(0.500_000_4)),
    )
    .expect_err("past the edge as given");
    assert!(matches!(err, HardCallRuleError::ThresholdOutOfRange { .. }));
}

#[test]
fn uncertain_evidence_without_a_choice_is_refused() {
    for (evidence, support) in [
        (bgen_evidence(), BGEN),
        (vcf_evidence(), VCF_GT_DS_GP),
        (pgen_evidence(), PGEN_WITH_DOSAGES),
    ] {
        let err =
            resolve_hard_call_rule("input", Some(&evidence), &support, None).expect_err("required");
        assert!(matches!(err, HardCallRuleError::ChoiceRequired { .. }));
    }
}

#[test]
fn the_bgen_refusal_lists_probability_and_dosage() {
    let err = resolve_hard_call_rule("chr1.bgen", Some(&bgen_evidence()), &BGEN, None).unwrap_err();
    assert_eq!(
        err.to_string(),
        "chr1.bgen stores genotype probabilities, not hard calls. Choose how hard calls are made:
  --hard-calls probability   most probable genotype if its probability is at least 0.9
                             (tune with --hard-call-min-probability)
  --hard-calls dosage        nearest whole genotype if the dosage is within 0.1 of it
                             (tune with --hard-call-max-dosage-distance)
empiroar analyses hard calls only; the genotype probabilities stay in chr1.bgen and are not copied."
    );
}

#[test]
fn the_vcf_refusal_lists_all_three_rules() {
    let err = resolve_hard_call_rule("cohort.vcf.gz", Some(&vcf_evidence()), &VCF_GT_DS_GP, None)
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "cohort.vcf.gz stores dosages (DS) and genotype probabilities (GP) as well as hard calls. \
Choose how hard calls are made:
  --hard-calls file          use GT as written; the dosages (DS) and genotype probabilities (GP) \
are ignored
  --hard-calls probability   most probable genotype if its probability is at least 0.9
                             (tune with --hard-call-min-probability)
  --hard-calls dosage        nearest whole genotype if the dosage is within 0.1 of it
                             (tune with --hard-call-max-dosage-distance)
empiroar analyses hard calls only; the dosages (DS) and genotype probabilities (GP) stay in \
cohort.vcf.gz and are not copied."
    );
}

#[test]
fn the_pgen_refusal_lists_file_only() {
    let err = resolve_hard_call_rule(
        "chr1.pgen",
        Some(&pgen_evidence()),
        &PGEN_WITH_DOSAGES,
        None,
    )
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "chr1.pgen stores dosages as well as hard calls. Choose how hard calls are made:
  --hard-calls file          use the hard-call track as written; the dosages are ignored
empiroar analyses hard calls only; the dosages stay in chr1.pgen and are not copied."
    );
}

#[test]
fn an_unsupported_rule_names_the_reason_and_the_rules_that_remain() {
    let err = resolve_hard_call_rule(
        "chr1.bgen",
        Some(&bgen_evidence()),
        &BGEN,
        Some(HardCallChoice::File),
    )
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "--hard-calls file cannot be used with chr1.bgen: BGEN stores no hard calls. \
Choose one of:
  --hard-calls probability   most probable genotype if its probability is at least 0.9
                             (tune with --hard-call-min-probability)
  --hard-calls dosage        nearest whole genotype if the dosage is within 0.1 of it
                             (tune with --hard-call-max-dosage-distance)"
    );

    let err =
        resolve_hard_call_rule("cohort.vcf.gz", None, &VCF_GT_ONLY, Some(DOSAGE)).unwrap_err();
    assert_eq!(
        err.to_string(),
        "--hard-calls dosage cannot be used with cohort.vcf.gz: the header declares neither \
FORMAT/DS nor FORMAT/GP. Choose one of:
  --hard-calls file          use GT as written"
    );
}
