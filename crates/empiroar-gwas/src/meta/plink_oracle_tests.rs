//! PLINK 1.9 `--meta-analysis + qt report-all` oracle for the IVW
//! fixed-effect and DerSimonian-Laird aggregators.
//!
//! Every cohort beta and SE under `tests/meta_reference/` is the exact decimal
//! of an `f32`-exact dyadic rational, so PLINK and empiroar pool the same
//! numbers and every difference is arithmetic or printing. Two tiers:
//!
//! - Tier 2, print-exact: each `f64` empiroar computes is printed the way
//!   PLINK prints it (`plink_oracle_support`) and must match `plink.meta`
//!   field for field, `N` and `NA` included. The only non-exact acceptance
//!   is PLINK's observed half-even rounding within [`tie_window`] of a
//!   5th-decimal midpoint, and a PLINK `P` below `P_FLOOR` (including `0`),
//!   which must be exactly `P_FLOOR` here.
//! - Tier 3, PLINK's doubles: `plink_readback.json` holds PLINK's pooled
//!   doubles, read back from runs on the inputs scaled by `2^60` (exactly
//!   equivariant; from `1e5` PLINK prints correctly rounded `%.4f`). Fixed-
//!   and random-effects beta are gated within the sum of both sides'
//!   forward-error bounds, and the fixed-effect SE against `sum(w)` recovered
//!   from a probe cohort. PLINK's random-effects beta is allowed the error of
//!   a DerSimonian-Laird `c` evaluated as `W - sum(w^2)/W`, which cancels when
//!   one weight dominates: its observed doubles are consistent with that
//!   form. empiroar's must be within the cancellation-free bound of the exact
//!   value on every row, so on the rows where PLINK's doubles need the
//!   naive-`c` allowance the two differ by PLINK's error. The random-effects SE
//!   is checked against the interval `|BETA(R)| / z` allows for the `%.4g`
//!   quantization of `P(R)`: a sanity check whose resolution (`1e-4` to
//!   `6e-3` relative on this fixture, about `1e-3`) is set by PLINK's 4
//!   significant digits, not a precision gate.
//!
//! In-crate so it can run the private `f64` stages. Regenerate with
//! `tests/meta_reference_oracle/refresh_plink_reference.py`;
//! `cargo test -p empiroar-gwas --lib meta::plink_oracle -- --nocapture`
//! prints the precision report.

use std::sync::OnceLock;

use serde::Deserialize;

use crate::entities::RegressionType;
use crate::meta::aggregator::{pooled_stages, PooledStages};
use crate::meta::plink_oracle_support::*;
use crate::meta::precision_bounds::*;
use crate::meta::result_record::HeterogeneityStatus;
use crate::stats::{normal_two_sided, P_FLOOR};

const META: &str = "plink.meta";

/// Assumed relative accuracy of PLINK's own p-value evaluation, far under the
/// `5e-4` relative step of a 4-digit `P(R)`; the probe's `p_formula` check
/// finds PLINK's `P` and `P(R)` equal to `%.4g` of `erfc(|z|/sqrt 2)` on every
/// probed `z`, heterogeneous `P(R)` included.
const PLINK_P_BUDGET: f64 = 1e-12;

#[derive(Debug, Deserialize)]
struct RawReadback {
    generator: String,
    plink_version: String,
    seed: u64,
    scale_exp: i32,
    variants: Vec<RawReadbackVariant>,
}

#[derive(Debug, Deserialize)]
struct RawReadbackVariant {
    snp: String,
    class: String,
    plink: RawPlink,
    exact: RawExact,
}

#[derive(Debug, Deserialize)]
struct RawPlink {
    fe_beta: String,
    re_beta: String,
    fe_beta_2p60: String,
    re_beta_2p60: String,
    probe_beta_in: String,
    probe_se_in: String,
    probe_pooled: String,
    probe_pooled_2p60: String,
    fe_se: String,
}

#[derive(Debug, Deserialize)]
struct RawExact {
    fe_beta: String,
    fe_se: String,
    sum_w: String,
    re_beta: String,
    tau2: String,
    dl_c: Option<String>,
    q_stat: Option<String>,
}

fn num(s: &str, what: &str) -> f64 {
    s.parse()
        .unwrap_or_else(|e| panic!("{what}: cannot parse {s:?}: {e}"))
}

/// PLINK's doubles for one variant.
#[derive(Debug)]
struct PlinkDoubles {
    fe_beta: f64,
    re_beta: f64,
    probe: (f64, f64),
    probe_pooled: f64,
    /// `sqrt(1/sum(w))` with `sum(w)` recovered from the probe run.
    fe_se: f64,
}

/// The rational evaluation of the published formulas on the same inputs.
#[derive(Debug)]
struct Exact {
    fe_beta: f64,
    fe_se: f64,
    sum_w: f64,
    re_beta: f64,
    tau2: f64,
    het: Option<(f64, f64)>,
}

struct Case {
    variant: Variant,
    class: String,
    stages: PooledStages,
    plink: PlinkDoubles,
    exact: Exact,
}

struct Fixture {
    readback: RawReadback,
    meta: MetaFile,
    cases: Vec<Case>,
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let mut variants = load_variants(
            "",
            ".assoc",
            "BETA",
            RegressionType::LinearRegression,
            |text| num(text, "BETA"),
        );
        let raw = read_required(&reference_path("plink_readback.json"));
        let readback: RawReadback =
            serde_json::from_str(&raw).expect("plink_readback.json is not valid JSON");
        let cases = readback
            .variants
            .iter()
            .map(|r| {
                let variant = variants
                    .remove(&r.snp)
                    .unwrap_or_else(|| panic!("{}: in plink_readback.json, not in .assoc", r.snp));
                let stages = pooled_stages(&variant.contributions)
                    .unwrap_or_else(|| panic!("{}: no pooled estimate", r.snp));
                let p = &r.plink;
                let e = &r.exact;
                Case {
                    class: r.class.clone(),
                    stages,
                    plink: PlinkDoubles {
                        fe_beta: num(&p.fe_beta, "fe_beta"),
                        re_beta: num(&p.re_beta, "re_beta"),
                        probe: (
                            num(&p.probe_beta_in, "probe beta"),
                            num(&p.probe_se_in, "probe se"),
                        ),
                        probe_pooled: num(&p.probe_pooled, "probe_pooled"),
                        fe_se: num(&p.fe_se, "fe_se"),
                    },
                    exact: Exact {
                        fe_beta: num(&e.fe_beta, "exact fe_beta"),
                        fe_se: num(&e.fe_se, "exact fe_se"),
                        sum_w: num(&e.sum_w, "exact sum_w"),
                        re_beta: num(&e.re_beta, "exact re_beta"),
                        tau2: num(&e.tau2, "exact tau2"),
                        het: match (&e.q_stat, &e.dl_c) {
                            (Some(q), Some(c)) => Some((num(q, "q_stat"), num(c, "dl_c"))),
                            (None, None) => None,
                            other => panic!("{}: partial heterogeneity {other:?}", r.snp),
                        },
                    },
                    variant,
                }
            })
            .collect();
        assert!(
            variants.is_empty(),
            "variants in .assoc without a readback record: {:?}",
            variants.keys().collect::<Vec<_>>()
        );
        Fixture {
            readback,
            meta: MetaFile::read(META),
            cases,
        }
    })
}

fn ours_fields(variant: &Variant, s: &PooledStages) -> Vec<Ours> {
    let (re_beta, re_p) = match s.re {
        Some(re) => (Ours::Effect(re.beta), Ours::P(re.p)),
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
        Ours::Effect(s.fe.beta),
        re_beta,
        q,
        i,
    ]
}

fn tier2() -> &'static Tier2 {
    static TIER2: OnceLock<Tier2> = OnceLock::new();
    TIER2.get_or_init(|| {
        let f = fixture();
        let ours = f
            .cases
            .iter()
            .map(|c| (c.variant.snp.clone(), ours_fields(&c.variant, &c.stages)))
            .collect();
        compare_with_plink(&f.meta, &ours)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Column {
    FeBeta,
    FeSe,
    ReBeta,
    /// empiroar's random-effects beta against the exact rational, within the
    /// cancellation-free bound on every row.
    ReBetaExact,
    ReSe,
    /// PLINK's side against the exact rational: checks the bounds assumed
    /// for PLINK's evaluation in [`Bounds::for_case`].
    PlinkFeBeta,
    PlinkFeSe,
    PlinkReBeta,
}

impl Column {
    const ALL: [Column; 8] = [
        Column::FeBeta,
        Column::FeSe,
        Column::ReBeta,
        Column::ReBetaExact,
        Column::ReSe,
        Column::PlinkFeBeta,
        Column::PlinkFeSe,
        Column::PlinkReBeta,
    ];

    fn name(self) -> &'static str {
        match self {
            Column::FeBeta => "fe beta vs PLINK double",
            Column::FeSe => "fe se vs probe-recovered",
            Column::ReBeta => "re beta vs PLINK double",
            Column::ReBetaExact => "re beta vs exact",
            Column::ReSe => "re se vs abs(BETA(R))/z(P(R))",
            Column::PlinkFeBeta => "PLINK fe beta vs exact",
            Column::PlinkFeSe => "probe-recovered fe se vs exact",
            Column::PlinkReBeta => "PLINK re beta vs exact",
        }
    }
}

/// Forward-error bounds for one case, absolute unless named `_rel`.
struct Bounds {
    fe_beta: f64,
    /// Relative error of the SE recovered from the probe run.
    probe_se_rel: f64,
    /// With the cancellation-free `c` bound.
    re_beta: f64,
    /// With `c = sum(w) - sum(w^2)/sum(w)` evaluated as written.
    re_beta_naive_c: f64,
    re_se_rel: f64,
    re_se_naive_c_rel: f64,
}

impl Bounds {
    /// Both sides evaluate the same published formulas, so one derivation
    /// bounds each: PLINK's fixed effect is `sum(b w) * (1/sum w)`, which
    /// `beta_bound` covers. PLINK's DerSimonian-Laird `c` is assumed to be
    /// the textbook `sum(w) - sum(w^2)/sum(w)` (naive-c bound);
    /// `plink_doubles_sit_inside_their_own_bounds` checks the assumption.
    fn for_case(c: &Case) -> Self {
        let inputs = c.variant.inputs();
        let k = c.variant.k();
        let fe_beta = beta_bound(k, 0.0, weighted_abs_beta(&inputs, 0.0));

        let mut probed = inputs.clone();
        probed.push(c.plink.probe);
        let fe_probed = beta_bound(k + 1, 0.0, weighted_abs_beta(&probed, 0.0));
        let numerator = fe_probed / (c.plink.probe.0 - c.plink.probe_pooled).abs();
        let denominator = (fe_beta + fe_probed) / (c.plink.probe_pooled - c.plink.fe_beta).abs();
        assert!(
            denominator < 0.5,
            "{}: probe moved the pooled beta too little to recover sum(w)",
            c.variant.snp
        );
        // sum(w) = w_p (b_p - beta') / (beta' - beta) is within delta of the
        // exact sum; sqrt(1/sum_w) halves that, plus the 25-digit text and parse.
        let delta = (numerator + denominator) / (1.0 - denominator);
        let probe_se_rel = delta / 2.0 + delta * delta + 2.0 * U;

        let tau2_error = |c_rel: fn(usize, f64, f64) -> f64| match c.exact.het {
            Some((q_stat, dl_c)) => {
                let dq = q_stat_bound(k, q_stat, c.exact.sum_w, fe_beta);
                tau2_bound(
                    q_stat,
                    (k - 1) as u32,
                    dl_c,
                    c_rel(k, c.exact.sum_w, dl_c),
                    dq,
                )
            }
            None => 0.0,
        };
        let strict = tau2_error(|k, _, _| dl_c_rel_bound(k));
        let naive_c = tau2_error(dl_c_naive_rel_bound);
        let min_var = min_variance(&inputs, c.exact.tau2);
        let s_tau = weighted_abs_beta(&inputs, c.exact.tau2);
        Bounds {
            fe_beta,
            probe_se_rel,
            re_beta: beta_bound(k, strict / min_var, s_tau),
            re_beta_naive_c: beta_bound(k, naive_c / min_var, s_tau),
            re_se_rel: se_rel_bound(k, strict / min_var),
            re_se_naive_c_rel: se_rel_bound(k, naive_c / min_var),
        }
    }
}

struct Measurement {
    snp: &'static str,
    column: Column,
    error: f64,
    bound: f64,
    rel: f64,
    ulps: Option<u64>,
}

impl Measurement {
    fn passes(&self) -> bool {
        self.error <= self.bound
    }

    fn ratio(&self) -> f64 {
        if self.bound > 0.0 {
            self.error / self.bound
        } else if self.error == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    }

    fn describe(&self) -> String {
        format!(
            "{} {}: error {:.3e} > bound {:.3e} (rel {:.3e}, {:?} ulp)",
            self.snp,
            self.column.name(),
            self.error,
            self.bound,
            self.rel,
            self.ulps
        )
    }
}

fn against(snp: &'static str, column: Column, ours: f64, plink: f64, bound: f64) -> Measurement {
    Measurement {
        snp,
        column,
        error: (ours - plink).abs(),
        bound,
        rel: rel_error(ours, plink),
        ulps: Some(ulps_f64(ours, plink)),
    }
}

/// `z` with `normal_two_sided(z) == p`, by bisection on the decreasing tail.
fn z_of(p: f64) -> f64 {
    let (mut lo, mut hi) = (0.0_f64, 40.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if normal_two_sided(mid) > p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The random-effects SE PLINK's `P(R)` admits: PLINK's `z = BETA(R)/SE(R)`
/// from its own doubles, so `SE(R) = |BETA(R)| / z` with `z` anywhere in the
/// preimage of the 4-significant-digit `P(R)`, `[p - h, p + h]`,
/// `h = 0.5 * 10^(e - 3)` for `p` in `[10^e, 10^(e+1))`, widened by
/// [`PLINK_P_BUDGET`] and the division's `u`. `None` where the interval is
/// unbounded or `P(R)` was floored.
fn re_se_interval(printed_p: &str, plink_re_beta: f64) -> Option<(f64, f64)> {
    let p: f64 = num(printed_p, "P(R)");
    if p < P_FLOOR || plink_re_beta == 0.0 {
        return None;
    }
    let exponent: i32 = format!("{p:e}")
        .split_once('e')
        .and_then(|(_, e)| e.parse().ok())
        .expect("exponent");
    let h = 0.5 * 10f64.powi(exponent - 3);
    let p_hi = (p + h) * (1.0 + PLINK_P_BUDGET);
    if p_hi >= 1.0 {
        return None;
    }
    let p_lo = (p - h) * (1.0 - PLINK_P_BUDGET);
    let beta = plink_re_beta.abs();
    Some((beta / z_of(p_lo) * (1.0 - U), beta / z_of(p_hi) * (1.0 + U)))
}

fn measure(case: &'static Case, stages: &PooledStages) -> Vec<Measurement> {
    let b = Bounds::for_case(case);
    let snp = case.variant.snp.as_str();
    let re = stages.re.expect("random effects for every fixture variant");
    let mut out = vec![against(
        snp,
        Column::FeBeta,
        stages.fe.beta,
        case.plink.fe_beta,
        2.0 * b.fe_beta,
    )];
    let fe_se_rel = se_rel_bound(case.variant.k(), 0.0);
    out.push(against(
        snp,
        Column::FeSe,
        stages.fe.se,
        case.plink.fe_se,
        (fe_se_rel + b.probe_se_rel) / (1.0 - b.probe_se_rel) * case.plink.fe_se,
    ));
    out.push(against(
        snp,
        Column::ReBeta,
        re.beta,
        case.plink.re_beta,
        b.re_beta + b.re_beta_naive_c,
    ));
    out.extend([
        against(
            snp,
            Column::ReBetaExact,
            re.beta,
            case.exact.re_beta,
            b.re_beta,
        ),
        against(
            snp,
            Column::PlinkFeBeta,
            case.plink.fe_beta,
            case.exact.fe_beta,
            b.fe_beta,
        ),
        against(
            snp,
            Column::PlinkFeSe,
            case.plink.fe_se,
            case.exact.fe_se,
            b.probe_se_rel * case.exact.fe_se,
        ),
        against(
            snp,
            Column::PlinkReBeta,
            case.plink.re_beta,
            case.exact.re_beta,
            b.re_beta_naive_c,
        ),
    ]);
    if let Some((lo, hi)) = re_se_interval(fixture().meta.field(snp, "P(R)"), case.plink.re_beta) {
        let lo = lo * (1.0 - b.re_se_naive_c_rel) * (1.0 - b.re_se_rel);
        let hi = hi / (1.0 - b.re_se_naive_c_rel) * (1.0 + b.re_se_rel);
        let center = 0.5 * (lo + hi);
        out.push(Measurement {
            snp,
            column: Column::ReSe,
            error: (re.se - center).abs(),
            bound: 0.5 * (hi - lo),
            rel: rel_error(re.se, center),
            ulps: None,
        });
    }
    out
}

fn measurements() -> &'static [Measurement] {
    static MEASUREMENTS: OnceLock<Vec<Measurement>> = OnceLock::new();
    MEASUREMENTS.get_or_init(|| {
        fixture()
            .cases
            .iter()
            .flat_map(|c| measure(c, &c.stages))
            .collect()
    })
}

fn assert_gated(column: Column) {
    let mut gated = 0usize;
    let failures: Vec<String> = measurements()
        .iter()
        .filter(|m| m.column == column)
        .inspect(|_| gated += 1)
        .filter(|m| !m.passes())
        .map(Measurement::describe)
        .collect();
    assert!(gated > 0, "{}: nothing gated", column.name());
    assert!(
        failures.is_empty(),
        "{} of {gated} cells fail {}:\n{}",
        failures.len(),
        column.name(),
        failures.join("\n")
    );
}

#[test]
fn qt_report_prints_like_plink() {
    let t = tier2();
    assert!(
        t.mismatches.is_empty(),
        "{} fields differ from plink.meta:\n{}",
        t.mismatches.len(),
        t.mismatches.join("\n")
    );
}

#[test]
fn fe_beta_matches_plink_double() {
    assert_gated(Column::FeBeta);
}

#[test]
fn fe_se_matches_probe_recovered_se() {
    assert_gated(Column::FeSe);
}

#[test]
fn re_beta_matches_plink_double() {
    assert_gated(Column::ReBeta);
}

#[test]
fn re_se_matches_plink_p_r() {
    assert_gated(Column::ReSe);
}

#[test]
fn re_beta_matches_exact_within_the_cancellation_free_bound() {
    assert_gated(Column::ReBetaExact);
}

/// The rows where PLINK's random-effects beta is outside the cancellation-free
/// bound: its double needs the naive-`c` allowance there.
fn plink_needs_naive_c(c: &Case) -> bool {
    (c.plink.re_beta - c.exact.re_beta).abs() > Bounds::for_case(c).re_beta
}

/// Fixture-coverage guard. `re_beta_matches_exact_within_the_cancellation_free_bound`
/// already makes empiroar closer to exact than PLINK on every row where PLINK
/// needs the naive-`c` allowance; this keeps a regenerated fixture from
/// silently dropping those rows and leaving that gate untested at high `W / c`.
#[test]
fn fixture_keeps_rows_where_plink_needs_the_naive_c_allowance() {
    let rows = fixture()
        .cases
        .iter()
        .filter(|c| plink_needs_naive_c(c))
        .count();
    assert!(
        rows >= 5,
        "only {rows} rows where PLINK's re beta needs the naive-c allowance"
    );
}

#[test]
fn plink_fixed_effect_is_sum_bw_times_reciprocal_sum_w() {
    for c in &fixture().cases {
        let inputs = c.variant.inputs();
        let emulated = if let [(beta, _)] = inputs[..] {
            beta
        } else {
            let (sum_w, sum_wb) = inputs.iter().fold((0.0_f64, 0.0_f64), |(w, wb), &(b, s)| {
                let weight = 1.0 / (s * s);
                (w + weight, wb + b * weight)
            });
            sum_wb * (1.0 / sum_w)
        };
        assert_eq!(
            emulated.to_bits(),
            c.plink.fe_beta.to_bits(),
            "{}: PLINK fixed effect {:e} is not sum(b*w)*(1/sum w) = {emulated:e}",
            c.variant.snp,
            c.plink.fe_beta
        );
    }
}

/// Also the Rust side of the tie rule on PLINK's own doubles: the generator
/// asserts `plink_meta.consistent_fixed4` on these same printed/double pairs,
/// and requires the `near_tie` rows to be half-even prints.
#[test]
fn readback_doubles_are_what_plink_printed() {
    let f = fixture();
    let scale = 2f64.powi(-f.readback.scale_exp);
    let mut ties = Vec::new();
    for (raw, c) in f.readback.variants.iter().zip(&f.cases) {
        let snp = c.variant.snp.as_str();
        for (scaled, value, what) in [
            (&raw.plink.fe_beta_2p60, c.plink.fe_beta, "BETA"),
            (&raw.plink.re_beta_2p60, c.plink.re_beta, "BETA(R)"),
            (
                &raw.plink.probe_pooled_2p60,
                c.plink.probe_pooled,
                "probe BETA",
            ),
        ] {
            assert_eq!(
                (num(scaled, what) * scale).to_bits(),
                value.to_bits(),
                "{snp} {what}: {scaled} * 2^-{} is not the recorded double",
                f.readback.scale_exp
            );
        }
        for (column, value) in [("BETA", c.plink.fe_beta), ("BETA(R)", c.plink.re_beta)] {
            let printed = f.meta.field(snp, column);
            match fixed4_accepts(printed, value) {
                Some(Accept::Tie) => ties.push((snp, column, printed)),
                Some(_) => {}
                None => panic!("{snp} {column}: PLINK printed {printed} for its double {value:e}"),
            }
        }
    }
    let near_ties: Vec<&str> = f
        .cases
        .iter()
        .filter(|c| c.class == "near_tie")
        .map(|c| c.variant.snp.as_str())
        .collect();
    assert_eq!(near_ties.len(), 2, "near_tie variants: {near_ties:?}");
    for snp in &near_ties {
        assert!(
            ties.iter()
                .any(|(s, column, _)| s == snp && *column == "BETA"),
            "{snp}: PLINK's BETA is not a half-even print of its double; ties {ties:?}"
        );
    }
    assert!(
        ties.iter()
            .any(|(_, column, printed)| *column == "BETA" && *printed == "-0.0000"),
        "no -0.0000 half-even print among {ties:?}"
    );
}

#[test]
fn plink_doubles_sit_inside_their_own_bounds() {
    for column in [Column::PlinkFeBeta, Column::PlinkFeSe, Column::PlinkReBeta] {
        assert_gated(column);
    }
}

#[test]
fn fixture_covers_presence_heterogeneity_and_p_edges() {
    let f = fixture();
    for k in 1..=N_COHORTS {
        let n = f.cases.iter().filter(|c| c.variant.k() == k).count();
        assert!(n >= 10, "only {n} variants with N = {k}");
    }
    let classes: Vec<&str> = f.cases.iter().map(|c| c.class.as_str()).collect();
    for class in [
        "single_study",
        "random",
        "noisy",
        "homogeneous",
        "heterogeneous",
        "se_spread",
        "extreme_z",
        "p_subnormal",
        "p_zero",
        "zero_beta",
        "identical_betas",
        "exact_tie",
        "near_tie",
        "wide",
    ] {
        assert!(classes.contains(&class), "no {class} variants");
    }
    let computed = f
        .cases
        .iter()
        .filter(|c| c.stages.status == HeterogeneityStatus::Computed)
        .count();
    assert!(computed >= 150, "only {computed} rows with heterogeneity");
    let tau2_positive = f.cases.iter().filter(|c| c.exact.tau2 > 0.0).count();
    assert!(
        tau2_positive >= 80,
        "only {tau2_positive} rows with tau2 > 0"
    );
    let t = tier2();
    assert!(t.tally("BETA").tie >= 1, "no BETA accepted as a tie");
    assert!(
        t.ties
            .iter()
            .any(|(_, column, printed)| column == "BETA" && printed == "-0.0000"),
        "no -0.0000 BETA accepted as a tie: {:?}",
        t.ties
    );
    assert!(t.tally("P").p_floor >= 5, "too few floored P");
    assert!(t.tally("P(R)").p_floor >= 1, "no floored P(R)");
    assert!(
        f.meta
            .rows
            .values()
            .any(|r| r.fields[f.meta.column("P")] == "0"),
        "no P printed as 0"
    );
    assert!(
        f.meta.rows.values().any(|r| {
            let p = num(&r.fields[f.meta.column("P")], "P");
            p > 0.0 && p < f64::MIN_POSITIVE
        }),
        "no subnormal P"
    );
    assert!(
        f.cases.iter().any(|c| c.exact.fe_beta == 0.0),
        "no exactly zero pooled beta"
    );
    assert!(
        f.meta
            .rows
            .values()
            .any(|r| r.fields[f.meta.column("Q")] == "1.0000"),
        "no identical-beta row with Q p = 1"
    );
    let re_se = measurements()
        .iter()
        .filter(|m| m.column == Column::ReSe)
        .count();
    assert!(re_se >= 150, "only {re_se} rows gate the re se");
}

#[test]
fn tier3_rejects_a_1e_12_relative_bias_on_fe_beta() {
    let mut nonzero = 0usize;
    let mut rejected = 0usize;
    for c in &fixture().cases {
        if c.plink.fe_beta == 0.0 {
            continue;
        }
        nonzero += 1;
        let mut biased = c.stages;
        biased.fe.beta *= 1.0 + 1e-12;
        let m = measure(c, &biased);
        if !m
            .iter()
            .find(|m| m.column == Column::FeBeta)
            .expect("fe")
            .passes()
        {
            rejected += 1;
        }
    }
    assert!(
        rejected * 10 >= nonzero * 9,
        "a 1e-12 relative bias on the fixed-effect beta fails only {rejected} of {nonzero} rows"
    );
}

#[test]
fn manifest_and_readback_match_the_fixture() {
    let f = fixture();
    let raw = read_required(&reference_path("manifest.json"));
    let v: serde_json::Value = serde_json::from_str(&raw).expect("manifest.json invalid JSON");
    assert_eq!(v["qt"], serde_json::Value::Bool(true));
    assert_eq!(v["effect_column"].as_str(), Some("BETA"));
    assert_eq!(v["n_cohorts"].as_u64(), Some(N_COHORTS as u64));
    assert_eq!(v["n_variants"].as_u64(), Some(f.meta.rows.len() as u64));
    assert_eq!(f.cases.len(), f.meta.rows.len());
    assert_eq!(
        v["plink_version"].as_str(),
        Some(f.readback.plink_version.as_str())
    );
    assert!(f.readback.plink_version.starts_with("PLINK v1.9"));
    assert_eq!(v["seed"].as_u64(), Some(f.readback.seed));
    assert!(f.readback.generator.ends_with("refresh_plink_reference.py"));
    let command = v["commands"]["plink.meta"]
        .as_str()
        .expect("commands.plink.meta");
    assert!(command.contains("--meta-analysis") && command.contains("+ qt report-all"));
    let classes: Vec<&str> = v["classes"]
        .as_array()
        .expect("classes")
        .iter()
        .filter_map(|c| c.as_str())
        .collect();
    for c in &f.cases {
        assert!(
            classes.contains(&c.class.as_str()),
            "{}: class {}",
            c.variant.snp,
            c.class
        );
    }
}

fn tier3_report(measurements: &[Measurement]) -> String {
    let mut out = String::from(
        "Tier 3 (qt): PLINK doubles\n\
         | column | n | max rel | median rel | max ulp | median ulp | max error/bound |\n\
         | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for column in Column::ALL {
        let ms: Vec<&Measurement> = measurements.iter().filter(|m| m.column == column).collect();
        let mut rel: Vec<f64> = ms.iter().map(|m| m.rel).collect();
        rel.sort_by(f64::total_cmp);
        let mut ulps: Vec<f64> = ms.iter().filter_map(|m| m.ulps.map(|u| u as f64)).collect();
        ulps.sort_by(f64::total_cmp);
        let worst = ms.iter().map(|m| m.ratio()).fold(0.0_f64, f64::max);
        let (max_ulp, median_ulp) = match ulps.last() {
            Some(max) => (format!("{max}"), format!("{}", median(&ulps))),
            None => ("-".into(), "-".into()),
        };
        out += &format!(
            "| {} | {} | {:.2e} | {:.2e} | {max_ulp} | {median_ulp} | {worst:.3} |\n",
            column.name(),
            ms.len(),
            rel[rel.len() - 1],
            median(&rel),
        );
    }
    out
}

#[test]
fn precision_report() {
    let f = fixture();
    println!(
        "PLINK 1.9 oracle (qt): {} variants, {}\n",
        f.cases.len(),
        f.readback.plink_version
    );
    println!(
        "{}",
        tier2().report("Tier 2 (qt): print-exact against plink.meta")
    );
    println!("{}", tier3_report(measurements()));
    let cancelling: Vec<&Case> = f.cases.iter().filter(|c| plink_needs_naive_c(c)).collect();
    let max_ulps = |a: fn(&Case) -> f64, b: fn(&Case) -> f64| {
        cancelling
            .iter()
            .map(|c| ulps_f64(a(c), b(c)))
            .max()
            .unwrap_or(0)
    };
    let ours = |c: &Case| c.stages.re.expect("re").beta;
    let plink = |c: &Case| c.plink.re_beta;
    let exact = |c: &Case| c.exact.re_beta;
    println!(
        "PLINK re beta outside the cancellation-free c bound: {} of {} rows, where its \
         observed doubles are consistent with a textbook W - sum(w^2)/W c that cancels. \
         There empiroar is up to {} ulp from exact, PLINK up to {} ulp, and the two differ \
         by up to {} ulp.",
        cancelling.len(),
        f.cases.len(),
        max_ulps(ours, exact),
        max_ulps(plink, exact),
        max_ulps(ours, plink),
    );
    let mut half_widths: Vec<f64> = f
        .cases
        .iter()
        .filter_map(|c| re_se_interval(f.meta.field(&c.variant.snp, "P(R)"), c.plink.re_beta))
        .map(|(lo, hi)| (hi - lo) / (hi + lo))
        .collect();
    half_widths.sort_by(f64::total_cmp);
    println!(
        "re se: a sanity check at the resolution of PLINK's 4-significant-digit P(R), \
         not a precision gate; relative half-width of the admitted interval median {:.1e}, \
         max {:.1e}.",
        median(&half_widths),
        half_widths.last().copied().unwrap_or(0.0),
    );
}
