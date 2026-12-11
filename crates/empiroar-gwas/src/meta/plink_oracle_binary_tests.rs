//! PLINK 1.9 `--meta-analysis + report-all` (no `qt`) oracle for the IVW
//! fixed-effect and DerSimonian-Laird aggregators on a binary trait.
//!
//! PLINK's case-control branch reads `OR` and prints `OR` / `OR(R)`.
//! [`MetaContribution`] has no odds-ratio field: its `beta` is the log-OR.
//! Every `OR` under `tests/meta_reference/binary/` is the exact decimal of a
//! double `D` whose glibc `log(D)` is an `f32`-exact dyadic, so `ln` of the
//! text is the log-OR PLINK pooled, bit for bit (the generator also checks
//! that the `+ logscale` BETA input gives a byte-identical report).
//!
//! Tier 2 only: every field of `plink.meta`, `OR = exp(beta)` and
//! `OR(R) = exp(beta_RE)` included, must print as PLINK printed it (rules in
//! `plink_oracle_support`). There is no Tier 3: PLINK's doubles are read back
//! by scaling the inputs by `2^60`, which an `OR` cannot express
//! (`OR^(2^60)` overflows) and a log-OR shift does not do exactly.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use crate::entities::RegressionType;
use crate::meta::aggregator::{pooled_stages, PooledStages};
use crate::meta::contribution::MetaContribution;
use crate::meta::plink_oracle_support::*;
use crate::meta::result_record::HeterogeneityStatus;

const META: &str = "binary/plink.meta";

fn log_or(text: &str) -> f64 {
    let odds_ratio: f64 = text
        .parse()
        .unwrap_or_else(|e| panic!("OR parse {text:?}: {e}"));
    assert!(
        odds_ratio.is_finite() && odds_ratio > 0.0,
        "OR {text:?} is not a positive finite odds ratio"
    );
    odds_ratio.ln()
}

struct Fixture {
    meta: MetaFile,
    cases: Vec<(Variant, PooledStages)>,
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let meta = MetaFile::read(META);
        assert!(
            meta.columns.iter().all(|c| c != "BETA"),
            "binary plink.meta has a BETA column; that is the + qt report"
        );
        let cases = load_variants(
            "binary/",
            ".assoc.logistic",
            "OR",
            RegressionType::LogisticRegression,
            log_or,
        )
        .into_values()
        .map(|v| {
            let stages = pooled_stages(&v.contributions)
                .unwrap_or_else(|| panic!("{}: no pooled estimate", v.snp));
            (v, stages)
        })
        .collect();
        Fixture { meta, cases }
    })
}

fn ours_fields(variant: &Variant, s: &PooledStages, log_or_bias: f64) -> Vec<Ours> {
    let (re_or, re_p) = match s.re {
        Some(re) => (Ours::Effect((re.beta + log_or_bias).exp()), Ours::P(re.p)),
        None => (Ours::Text("NA".into()), Ours::Text("NA".into())),
    };
    let [q, i] = heterogeneity_fields(s.q_p, s.i2);
    vec![
        Ours::Text(variant.chrom.clone()),
        Ours::Text(variant.bp.clone()),
        Ours::Text(variant.snp.clone()),
        Ours::Text(variant.a1.clone()),
        Ours::Text(variant.a2.clone()),
        Ours::Text(s.n_studies.to_string()),
        Ours::P(s.fe.p),
        re_p,
        Ours::Effect((s.fe.beta + log_or_bias).exp()),
        re_or,
        q,
        i,
    ]
}

fn compare(log_or_bias: f64) -> Tier2 {
    let f = fixture();
    let ours: BTreeMap<String, Vec<Ours>> = f
        .cases
        .iter()
        .map(|(v, s)| (v.snp.clone(), ours_fields(v, s, log_or_bias)))
        .collect();
    compare_with_plink(&f.meta, &ours)
}

fn tier2() -> &'static Tier2 {
    static TIER2: OnceLock<Tier2> = OnceLock::new();
    TIER2.get_or_init(|| compare(0.0))
}

#[test]
fn binary_report_prints_like_plink() {
    let t = tier2();
    assert!(
        t.mismatches.is_empty(),
        "{} fields differ from binary/plink.meta:\n{}",
        t.mismatches.len(),
        t.mismatches.join("\n")
    );
}

#[test]
fn binary_meta_contribution_stores_log_or_in_beta() {
    let (variant, _) = &fixture().cases[0];
    let c: &MetaContribution = &variant.contributions[0];
    assert_eq!(c.regression_type, RegressionType::LogisticRegression);
    let first = read_required(&reference_path(&format!(
        "binary/cohort{}.assoc.logistic",
        c.cohort_idx + 1
    )));
    let row = first
        .lines()
        .find(|l| l.split_whitespace().nth(1) == Some(variant.snp.as_str()))
        .expect("row");
    let or_text = row.split_whitespace().nth(7).expect("OR");
    assert_eq!(f64::from(c.beta).to_bits(), log_or(or_text).to_bits());
}

#[test]
fn binary_fixture_covers_presence_heterogeneity_and_p_edges() {
    let f = fixture();
    for k in 1..=N_COHORTS {
        let n = f.cases.iter().filter(|(v, _)| v.k() == k).count();
        assert!(n >= 10, "only {n} binary variants with N = {k}");
    }
    let heterogeneous = f
        .cases
        .iter()
        .filter(|(_, s)| s.status == HeterogeneityStatus::Computed && s.i2 > 0.0)
        .count();
    assert!(
        heterogeneous >= 40,
        "only {heterogeneous} binary rows with I2 > 0"
    );
    let t = tier2();
    assert!(t.tally("P").p_floor >= 5, "too few floored binary P");
    assert!(
        f.meta.rows.values().any(|r| {
            let p: f64 = r.fields[f.meta.column("P")].parse().expect("P");
            p > 0.0 && p < f64::MIN_POSITIVE
        }),
        "no subnormal binary P"
    );
    assert!(
        f.meta
            .rows
            .values()
            .any(|r| r.fields[f.meta.column("OR")] == "1.0000"),
        "no OR = 1 (zero log-OR) row"
    );
}

#[test]
fn binary_tier2_rejects_a_1e_3_log_or_bias() {
    let biased = compare(1e-3);
    let t = biased.tally("OR");
    let rejected = t.fields - t.exact - t.tie;
    assert!(
        rejected * 10 >= t.fields * 9,
        "a 1e-3 log-OR bias changes only {rejected} of {} OR fields",
        t.fields
    );
}

#[test]
fn binary_manifest_records_the_or_path() {
    let f = fixture();
    let raw = read_required(&reference_path("binary/manifest.json"));
    let v: serde_json::Value = serde_json::from_str(&raw).expect("manifest.json invalid JSON");
    assert_eq!(v["qt"], serde_json::Value::Bool(false));
    assert_eq!(v["effect_column"].as_str(), Some("OR"));
    assert_eq!(v["n_cohorts"].as_u64(), Some(N_COHORTS as u64));
    assert_eq!(v["n_variants"].as_u64(), Some(f.meta.rows.len() as u64));
    assert_eq!(f.cases.len(), f.meta.rows.len());
    assert!(v["plink_version"]
        .as_str()
        .is_some_and(|s| s.starts_with("PLINK v1.9")));
    let command = v["command"].as_str().expect("command must be a string");
    assert!(command.contains("--meta-analysis") && command.contains("+ report-all"));
    assert!(
        !command.contains(" qt") && !command.contains("logscale"),
        "binary oracle command must not use qt or logscale: {command}"
    );
    assert!(v["logscale_check"]
        .as_str()
        .is_some_and(|s| s.contains("logscale")));
    assert!(v["tier3"].as_str().is_some_and(|s| s.starts_with("none")));
}

#[test]
fn binary_precision_report() {
    println!(
        "PLINK 1.9 oracle (binary): {} variants\n",
        fixture().cases.len()
    );
    println!(
        "{}",
        tier2().report("Tier 2 (binary): print-exact against binary/plink.meta")
    );
}
