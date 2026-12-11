//! The bitmap walk against per-sample scalar oracles on random cohorts.
//!
//! The exact oracle takes the first match over every filling of a sample's
//! missing calls (3^k, k <= 4), using all conditions as written, so it also
//! checks that dropping shadowed conditions is safe. The Kleene oracle is the
//! documented null-if-ambiguous rule, one sample at a time, over the kept
//! conditions. Each variant is stored in the spec orientation, swapped, or
//! both (the swapped row then holds unrelated calls the walk must ignore),
//! and every combo of a case shares one call table. Each site holds one ALT,
//! so a variant stored only swapped is biallelic and remappable; a swap at a
//! multiallelic site is skipped before the walk (see the resolver tests).

use proptest::prelude::*;
use proptest::sample::subsequence;
use serde_json::json;

use crate::test_cohort::{call_table, evaluate, Geno};
use crate::MissingPolicy;

const IDS: [(&str, &str); 4] = [
    ("chr1:100:A:G", "chr1:100:G:A"),
    ("chr1:200:C:T", "chr1:200:T:C"),
    ("chr2:300:G:A", "chr2:300:A:G"),
    ("chr3:400:T:C", "chr3:400:C:T"),
];

#[derive(Debug, Clone, Copy)]
enum Stored {
    Exact,
    Swapped,
    /// Both orientations; the swapped row holds the decoy calls.
    Both,
}

#[derive(Debug, Clone)]
struct Condition {
    value: u8,
    /// (variant index, call-set bits, never all three), at most one term per variant.
    terms: Vec<(usize, u8)>,
}

impl Condition {
    /// Kleene AND: false if any term is false, unknown if any call is missing.
    fn truth(&self, genotypes: &[Vec<Geno>], sample: usize) -> Option<bool> {
        let mut unknown = false;
        for &(v, bits) in &self.terms {
            match genotypes[v][sample] {
                Some(call) if bits & (1 << call) == 0 => return Some(false),
                Some(_) => {}
                None => unknown = true,
            }
        }
        (!unknown).then_some(true)
    }

    /// Every term of `self` is implied by a term of `later` on its variant.
    fn shadows(&self, later: &Condition) -> bool {
        self.terms.iter().all(|&(v, bits)| {
            later
                .terms
                .iter()
                .any(|&(w, later_bits)| w == v && later_bits & !bits == 0)
        })
    }
}

#[derive(Debug, Clone)]
struct ComboDef {
    conditions: Vec<Condition>,
    default: Option<u8>,
}

impl ComboDef {
    fn json(&self, name: &str) -> String {
        let conditions: Vec<_> = self
            .conditions
            .iter()
            .map(|c| {
                let calls: Vec<_> = c
                    .terms
                    .iter()
                    .map(|&(v, bits)| {
                        let set: Vec<u8> = (0..=2).filter(|k| bits & (1 << k) != 0).collect();
                        json!({"variant": IDS[v].0, "call": set})
                    })
                    .collect();
                json!({"output_value": c.value, "variant_calls": calls})
            })
            .collect();
        json!({"type": "multicombo", "name": name, "default_value": self.default, "conditions": conditions})
            .to_string()
    }

    fn referenced(&self) -> Vec<usize> {
        let mut vars: Vec<usize> = self
            .conditions
            .iter()
            .flat_map(|c| c.terms.iter().map(|&(v, _)| v))
            .collect();
        vars.sort_unstable();
        vars.dedup();
        vars
    }

    /// The conditions left after dropping every one an earlier kept one shadows.
    fn kept(&self) -> Vec<&Condition> {
        let mut kept: Vec<&Condition> = Vec::new();
        for condition in &self.conditions {
            if !kept.iter().any(|earlier| earlier.shadows(condition)) {
                kept.push(condition);
            }
        }
        kept
    }

    fn first_match(&self, calls: &[u8]) -> Option<u8> {
        self.conditions
            .iter()
            .find(|c| c.terms.iter().all(|&(v, bits)| bits & (1 << calls[v]) != 0))
            .map_or(self.default, |c| Some(c.value))
    }

    fn missing_at(&self, genotypes: &[Vec<Geno>], sample: usize) -> Vec<usize> {
        self.referenced()
            .into_iter()
            .filter(|&v| genotypes[v][sample].is_none())
            .collect()
    }

    /// The value every filling of the missing calls agrees on, else null.
    fn exact(&self, genotypes: &[Vec<Geno>], sample: usize) -> Option<u8> {
        let base: Vec<u8> = genotypes
            .iter()
            .map(|row| row[sample].unwrap_or(0))
            .collect();
        let mut fillings = vec![base];
        for v in self.missing_at(genotypes, sample) {
            fillings = fillings
                .into_iter()
                .flat_map(|f| {
                    (0..=2).map(move |k| {
                        let mut f = f.clone();
                        f[v] = k;
                        f
                    })
                })
                .collect();
        }
        let first = self.first_match(&fillings[0]);
        fillings
            .iter()
            .all(|f| self.first_match(f) == first)
            .then_some(first)
            .flatten()
    }

    /// Candidates are the values of kept conditions not ruled out before the
    /// first definite match, plus that match or the default; null when they
    /// disagree or the default is null.
    fn kleene(&self, genotypes: &[Vec<Geno>], sample: usize) -> Option<u8> {
        let mut candidates = Vec::new();
        let mut matched = None;
        for condition in self.kept() {
            match condition.truth(genotypes, sample) {
                Some(false) => {}
                None => candidates.push(Some(condition.value)),
                Some(true) => {
                    matched = Some(condition.value);
                    break;
                }
            }
        }
        candidates.push(matched.or(self.default));
        let first = candidates[0];
        candidates
            .iter()
            .all(|&c| c == first)
            .then_some(first)
            .flatten()
    }

    fn glow(&self, genotypes: &[Vec<Geno>], sample: usize) -> Option<u8> {
        if !self.missing_at(genotypes, sample).is_empty() {
            return self.default;
        }
        let calls: Vec<u8> = genotypes
            .iter()
            .map(|row| row[sample].unwrap_or(0))
            .collect();
        self.first_match(&calls)
    }
}

#[derive(Debug, Clone)]
struct Case {
    /// Spec-orientation genotypes, one row per variant.
    genotypes: Vec<Vec<Geno>>,
    stored: Vec<Stored>,
    /// Spec-orientation calls of the swapped row of a `Both` variant.
    decoys: Vec<Vec<Geno>>,
    combos: Vec<ComboDef>,
}

impl Case {
    fn jsonl(&self) -> String {
        let lines: Vec<String> = self
            .combos
            .iter()
            .enumerate()
            .map(|(i, combo)| combo.json(&format!("p{i}")))
            .collect();
        lines.join("\n")
    }

    /// Dataset rows: a swapped row is stored under the swapped id with
    /// mirrored calls.
    fn dataset(&self) -> Vec<(&'static str, Vec<Geno>)> {
        let mirrored = |row: &[Geno]| row.iter().map(|g| g.map(|k| 2 - k)).collect();
        let mut rows = Vec::new();
        for (v, stored) in self.stored.iter().enumerate() {
            match stored {
                Stored::Exact => rows.push((IDS[v].0, self.genotypes[v].clone())),
                Stored::Swapped => rows.push((IDS[v].1, mirrored(&self.genotypes[v]))),
                Stored::Both => {
                    rows.push((IDS[v].0, self.genotypes[v].clone()));
                    rows.push((IDS[v].1, mirrored(&self.decoys[v])));
                }
            }
        }
        rows
    }

    /// Per-combo, per-sample values from one shared call table.
    fn walk(&self, policy: MissingPolicy) -> Vec<Vec<Geno>> {
        let dataset = self.dataset();
        let rows: Vec<(&str, &[Geno])> =
            dataset.iter().map(|(id, g)| (*id, g.as_slice())).collect();
        evaluate(&self.jsonl(), &call_table(&rows), policy)
    }
}

fn geno() -> impl Strategy<Value = Geno> {
    prop_oneof![1 => Just(None), 3 => (0u8..=2).prop_map(Some)]
}

fn stored() -> impl Strategy<Value = Stored> {
    prop_oneof![
        Just(Stored::Exact),
        Just(Stored::Swapped),
        Just(Stored::Both)
    ]
}

fn condition(k: usize) -> impl Strategy<Value = Condition> {
    let variants: Vec<usize> = (0..k).collect();
    (
        0u8..=2,
        subsequence(variants, 1..=k.min(3)),
        proptest::collection::vec(1u8..=6, k),
    )
        .prop_map(|(value, vars, bits)| Condition {
            value,
            terms: vars.into_iter().map(|v| (v, bits[v])).collect(),
        })
}

fn combo(k: usize) -> impl Strategy<Value = ComboDef> {
    (
        proptest::collection::vec(condition(k), 1..=5),
        prop_oneof![Just(None), (0u8..=2).prop_map(Some)],
    )
        .prop_map(|(conditions, default)| ComboDef {
            conditions,
            default,
        })
}

fn case() -> impl Strategy<Value = Case> {
    (1usize..=4, 1usize..=40).prop_flat_map(|(k, n)| {
        let rows = || proptest::collection::vec(proptest::collection::vec(geno(), n), k);
        (
            rows(),
            proptest::collection::vec(stored(), k),
            rows(),
            proptest::collection::vec(combo(k), 1..=3),
        )
            .prop_map(|(genotypes, stored, decoys, combos)| Case {
                genotypes,
                stored,
                decoys,
                combos,
            })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    #[test]
    fn null_if_ambiguous_is_the_kleene_rule_and_never_wrong(case in case()) {
        let walks = case.walk(MissingPolicy::NullIfAmbiguous);
        prop_assert_eq!(walks.len(), case.combos.len());
        for (c, (combo, walk)) in case.combos.iter().zip(&walks).enumerate() {
            for (sample, &value) in walk.iter().enumerate() {
                prop_assert_eq!(
                    value,
                    combo.kleene(&case.genotypes, sample),
                    "combo {} sample {}", c, sample
                );
                if value.is_some() || combo.missing_at(&case.genotypes, sample).is_empty() {
                    prop_assert_eq!(
                        value,
                        combo.exact(&case.genotypes, sample),
                        "combo {} sample {}", c, sample
                    );
                }
            }
        }
    }

    #[test]
    fn default_if_any_missing_matches_the_glow_rule(case in case()) {
        let walks = case.walk(MissingPolicy::DefaultIfAnyMissing);
        for (c, (combo, walk)) in case.combos.iter().zip(&walks).enumerate() {
            for (sample, &value) in walk.iter().enumerate() {
                prop_assert_eq!(
                    value,
                    combo.glow(&case.genotypes, sample),
                    "combo {} sample {}", c, sample
                );
            }
        }
    }
}
