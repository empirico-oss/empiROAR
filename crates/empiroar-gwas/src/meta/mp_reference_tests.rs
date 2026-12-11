//! Tier 1 forward-error-bounded gates for the IVW aggregators against a
//! 50-digit reference.
//!
//! `tests/meta_reference/mp/expected.json` is written by
//! `tests/meta_reference_oracle/refresh_mp_reference.py`, which evaluates the
//! published fixed-effect, Cochran (1954), Higgins and Thompson (2002) and
//! DerSimonian and Laird (1986) formulas with exact rationals and 50-digit
//! mpmath. Every per-cohort input is a dyadic rational, exact in `f32`, so the
//! aggregator pools exactly the numbers the reference pooled and every
//! difference is arithmetic error in this crate.
//!
//! Measures the private `f64` stages through `aggregator::pooled_stages`,
//! which the PLINK oracle (`meta::plink_oracle_tests`) shares, as well as the
//! full `aggregate` that narrows to the written row;
//! `written_columns_correctly_rounded` is the one check that the rows are
//! those stages.
//!
//! Every gate is a forward-error bound in `u = f64::EPSILON / 2`, derived on
//! the bound's own function here or in `meta::precision_bounds`, plus two
//! measured library-accuracy budgets that are not derived: [`ERFC_BUDGET`] for
//! `libm::erfc` and [`GAMMA_UR_BUDGET`] for `statrs` `gamma_ur`. Every
//! `(case, column)` must sit inside its bound.
//!
//! `cargo test -p empiroar-gwas --lib meta::aggregator::mp_reference_tests -- --nocapture`
//! prints the precision report.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use serde::Deserialize;

use super::*;
use crate::entities::RegressionType;
use crate::meta::precision_bounds::*;
use crate::stats::P_FLOOR;

/// Measured library-accuracy budget, not a derived bound: `libm::erfc`'s own
/// relative error at an exact `f64` argument. Over the fixture it is `0`
/// beyond the argument's conditioning (`precision_report` prints it);
/// `16 EPS` leaves headroom for the deep tail rounding `exp(-x^2)`.
const ERFC_BUDGET: f64 = 16.0 * f64::EPSILON;

/// Measured library-accuracy budget, not a derived bound:
/// `statrs::function::gamma::gamma_ur`'s own relative error at an exact
/// `f64` argument. statrs publishes no accuracy bound. Over the fixture the
/// worst is `8.04e-14` total, `4.59e-14` beyond the argument's conditioning
/// (`precision_report` prints both); `2e-13` keeps about 4x headroom.
const GAMMA_UR_BUDGET: f64 = 2e-13;

/// Reference p-values below this are checked as "the output is exactly
/// `P_FLOOR`"; at or above it, relatively. The generator rejects draws with a
/// reference p in `[1e-310, 1e-300)`, so no case straddles the switch.
const RELATIVE_P_MIN: f64 = 1e-300;

fn fixture_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/meta_reference/mp/expected.json")
}

#[derive(Debug, Deserialize)]
struct RawFixture {
    generator: String,
    seed: u64,
    mpmath_version: String,
    dps: u32,
    significant_digits: u32,
    cases: Vec<RawCase>,
}

#[derive(Debug, Deserialize)]
struct RawCase {
    id: String,
    class: String,
    scale: String,
    inputs: Vec<RawInput>,
    fe: RawPooled,
    re: RawRandomEffects,
    het: RawHeterogeneity,
}

#[derive(Debug, Deserialize)]
struct RawInput {
    beta: String,
    se: String,
}

#[derive(Debug, Deserialize)]
struct RawPooled {
    beta: String,
    se: String,
    z: String,
    p: String,
    sum_w: String,
}

#[derive(Debug, Deserialize)]
struct RawRandomEffects {
    beta: String,
    se: String,
    z: String,
    p: String,
    tau2: String,
    dl_c: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawHeterogeneity {
    df: u32,
    q_stat: Option<String>,
    q_p: Option<String>,
    i2: Option<String>,
}

/// A pooled reference row. `*_f32` are the decimal strings parsed straight to
/// `f32`, i.e. the correctly rounded reference, not a double rounding through
/// `f64`.
#[derive(Debug, Clone, Copy)]
struct Pooled {
    beta: f64,
    se: f64,
    z: f64,
    p: f64,
    beta_f32: f32,
    se_f32: f32,
    z_f32: f32,
}

#[derive(Debug, Clone, Copy)]
struct Heterogeneity {
    df: u32,
    q_stat: f64,
    q_p: f64,
    i2: f64,
}

#[derive(Debug)]
struct Case {
    id: String,
    class: String,
    scale: String,
    /// `(beta, se)` per cohort, exact.
    inputs: Vec<(f32, f32)>,
    fe: Pooled,
    re: Pooled,
    sum_w: f64,
    tau2: f64,
    dl_c: Option<f64>,
    het: Option<Heterogeneity>,
}

struct Fixture {
    raw: RawFixture,
    cases: Vec<Case>,
}

fn num<T: std::str::FromStr>(s: &str, what: &str) -> T
where
    T::Err: std::fmt::Debug,
{
    s.parse()
        .unwrap_or_else(|e| panic!("{what}: cannot parse {s:?}: {e:?}"))
}

fn pooled(beta: &str, se: &str, z: &str, p: &str) -> Pooled {
    Pooled {
        beta: num(beta, "beta"),
        se: num(se, "se"),
        z: num(z, "z"),
        p: num(p, "p"),
        beta_f32: num(beta, "beta"),
        se_f32: num(se, "se"),
        z_f32: num(z, "z"),
    }
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let path = fixture_path();
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let raw: RawFixture =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
        let cases = raw
            .cases
            .iter()
            .map(|c| Case {
                id: c.id.clone(),
                class: c.class.clone(),
                scale: c.scale.clone(),
                inputs: c
                    .inputs
                    .iter()
                    .map(|i| (num(&i.beta, "input beta"), num(&i.se, "input se")))
                    .collect(),
                fe: pooled(&c.fe.beta, &c.fe.se, &c.fe.z, &c.fe.p),
                re: pooled(&c.re.beta, &c.re.se, &c.re.z, &c.re.p),
                sum_w: num(&c.fe.sum_w, "sum_w"),
                tau2: num(&c.re.tau2, "tau2"),
                dl_c: c.re.dl_c.as_deref().map(|s| num(s, "dl_c")),
                het: match (&c.het.q_stat, &c.het.q_p, &c.het.i2) {
                    (Some(q), Some(q_p), Some(i2)) => Some(Heterogeneity {
                        df: c.het.df,
                        q_stat: num(q, "q_stat"),
                        q_p: num(q_p, "q_p"),
                        i2: num(i2, "i2"),
                    }),
                    (None, None, None) => None,
                    other => panic!("{}: partial heterogeneity {other:?}", c.id),
                },
            })
            .collect();
        Fixture { raw, cases }
    })
}

impl Case {
    fn k(&self) -> usize {
        self.inputs.len()
    }

    fn regression_type(&self) -> RegressionType {
        match self.scale.as_str() {
            "qt" => RegressionType::LinearRegression,
            "binary" => RegressionType::LogisticRegression,
            other => panic!("{}: unknown scale {other}", self.id),
        }
    }

    fn contributions(&self) -> Vec<MetaContribution> {
        self.inputs
            .iter()
            .enumerate()
            .map(|(i, &(beta, se))| MetaContribution {
                cohort_idx: i as u16,
                beta,
                se,
                n_samples: 1000,
                n_cases: 0,
                n_controls: 0,
                n_alt_alleles: 100,
                n_ref_alleles: 1900,
                regression_type: self.regression_type(),
                min_cell_count: 0,
            })
            .collect()
    }

    fn inputs_f64(&self) -> Vec<(f64, f64)> {
        self.inputs
            .iter()
            .map(|&(beta, se)| (f64::from(beta), f64::from(se)))
            .collect()
    }

    fn weighted_abs_beta(&self, tau2: f64) -> f64 {
        weighted_abs_beta(&self.inputs_f64(), tau2)
    }

    fn min_variance(&self, tau2: f64) -> f64 {
        min_variance(&self.inputs_f64(), tau2)
    }
}

/// What the aggregator produced for one case: the `f64` stages and the two
/// written rows.
struct Computed {
    stages: PooledStages,
    tau2: f64,
    re: StageEstimate,
    fe_row: MetaResult,
    re_row: MetaResult,
}

fn compute(case: &Case) -> Computed {
    let contributions = case.contributions();
    let stages = pooled_stages(&contributions).expect("fixed effect");
    assert_eq!(
        usize::from(stages.n_studies),
        case.k(),
        "{}: every input is usable",
        case.id
    );
    let tau2 = stages.tau2.expect("tau2");
    let re = stages.re.expect("random effects");
    let (beta, se) = pooled_with_tau2(&case.inputs_f64(), tau2);
    assert!(
        beta.to_bits() == re.beta.to_bits() && se.to_bits() == re.se.to_bits(),
        "{}: random effects ({:e}, {:e}) were not pooled with the measured tau2 {tau2:e}, \
         which gives ({beta:e}, {se:e})",
        case.id,
        re.beta,
        re.se
    );

    let resolver = Arc::new(CohortResolver::new(
        (0..case.k()).map(|i| format!("cohort{i}")).collect(),
    ));
    let key = VariantKey::new(Arc::from("phe"), Arc::from("chr1:100:A:G"));
    let row = |agg: &dyn VariantMetaAggregator| {
        agg.aggregate(&key, Arc::from("chr1"), 100, &contributions)
            .expect("aggregate emits a row")
    };
    Computed {
        stages,
        tau2,
        re,
        fe_row: row(&InverseVarianceFE::new(Arc::clone(&resolver))),
        re_row: row(&InverseVarianceReDl::new(resolver)),
    }
}

/// Random-effects beta and SE pooled with weights `1/(se^2 + tau2)` in the
/// order `compute_random_effects_dl` uses. Bit equality with its output ties
/// the separately measured `tau2` to the random-effects row.
fn pooled_with_tau2(inputs: &[(f64, f64)], tau2: f64) -> (f64, f64) {
    let (sum_w, sum_wb) = inputs
        .iter()
        .fold((0.0_f64, 0.0_f64), |(w, wb), &(beta, se)| {
            let weight = 1.0 / ((se * se) + tau2);
            (w + weight, wb + weight * beta)
        });
    (sum_wb / sum_w, (1.0 / sum_w).sqrt())
}

fn computed() -> &'static [(&'static Case, Computed)] {
    static COMPUTED: OnceLock<Vec<(&'static Case, Computed)>> = OnceLock::new();
    COMPUTED.get_or_init(|| fixture().cases.iter().map(|c| (c, compute(c))).collect())
}

/// Pooled z, absolute: `fl(beta/se)` with `|Δbeta| <= beta_abs` and
/// `|Δse| <= se_rel * se` moves z by `beta_abs/se + |z| se_rel`; the division
/// and the reference parse add `2u |z|`.
fn z_bound(beta_abs: f64, se_rel: f64, se: f64, z: f64) -> f64 {
    beta_abs / se + z.abs() * (se_rel + 2.0 * U)
}

/// Two-sided normal p, absolute. `None` means the output must be exactly
/// `P_FLOOR` (the reference is below it).
///
/// `|d ln p / dz| = phi(z) / Phi_bar(z) < (z + sqrt(z^2 + 4)) / 2 <= |z| + 1`
/// (Birnbaum's Mills-ratio bound). The z error reaching `erfc` is `z_abs` plus
/// `2u |z|` from `fl(|z| / SQRT_2)` and the rounded constant, so
/// `|Δp| / p <= expm1((|z| + 1)(z_abs + 2u |z|)) + ERFC_BUDGET + u`.
fn p_bound(p: f64, z: f64, z_abs: f64) -> Option<f64> {
    if p < P_FLOOR {
        return None;
    }
    let propagated = ((z.abs() + 1.0) * (z_abs + 2.0 * U * z.abs())).exp_m1();
    Some(p * (propagated + ERFC_BUDGET + U))
}

/// Cochran Q p-value, absolute. `None` means the output must be exactly
/// `P_FLOOR`.
///
/// `q_p(Q) = Γ(df/2, Q/2) / Γ(df/2)`. For `df >= 2`, `Γ(a, x) >= x^(a-1) e^(-x)`
/// (since `t^(a-1) >= x^(a-1)` on `t >= x`), so `|d ln q_p / dQ| <= 1/2`. For
/// `df = 1`, `q_p = 2 Phi_bar(sqrt Q)` and the Mills-ratio bound gives
/// `1/2 + 1/(2 sqrt Q)`, whose integral over `[Q - ΔQ, Q + ΔQ]` is
/// `ΔQ/2 + sqrt(Q + ΔQ) - sqrt(max(0, Q - ΔQ))`. Then
/// `|Δq_p| / q_p <= expm1(that) + GAMMA_UR_BUDGET + u`.
fn q_p_bound(het: &Heterogeneity, dq: f64) -> Option<f64> {
    if het.q_p < P_FLOOR {
        return None;
    }
    let log_sensitivity = if het.df >= 2 {
        dq / 2.0
    } else {
        dq / 2.0 + (het.q_stat + dq).sqrt() - (het.q_stat - dq).max(0.0).sqrt()
    };
    Some(het.q_p * (log_sensitivity.exp_m1() + GAMMA_UR_BUDGET + U))
}

/// `I2 = 100 * clamp((Q - df)/Q, 0, 1)`, absolute. When `Q + ΔQ < df` the
/// output must be exactly `0`. Otherwise `d/dQ (1 - df/Q) = df/Q^2`, so the Q
/// error contributes `100 df ΔQ / (Q (Q - ΔQ))`; the subtraction, division,
/// `* 100` and the reference parse add `4u I2`.
fn i2_bound(het: &Heterogeneity, dq: f64) -> f64 {
    let df = f64::from(het.df);
    if het.q_stat + dq < df {
        return 0.0;
    }
    100.0 * df * dq / (het.q_stat * (het.q_stat - dq)) + 4.0 * U * het.i2
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Column {
    FeBeta,
    FeSe,
    FeZ,
    FeP,
    Tau2,
    ReBeta,
    ReSe,
    ReZ,
    ReP,
    QP,
    I2,
    FeMetaBeta,
    FeMetaSe,
    FeMetaZ,
    ReMetaBeta,
    ReMetaSe,
    ReMetaZ,
}

impl Column {
    fn name(self) -> &'static str {
        match self {
            Column::FeBeta => "fe.beta",
            Column::FeSe => "fe.se",
            Column::FeZ => "fe.z",
            Column::FeP => "fe.p",
            Column::Tau2 => "re.tau2",
            Column::ReBeta => "re.beta",
            Column::ReSe => "re.se",
            Column::ReZ => "re.z",
            Column::ReP => "re.p",
            Column::QP => "het.q_p",
            Column::I2 => "het.i2",
            Column::FeMetaBeta => "IVW_FE.meta_beta",
            Column::FeMetaSe => "IVW_FE.meta_se",
            Column::FeMetaZ => "IVW_FE.meta_z",
            Column::ReMetaBeta => "IVW_RE_DL.meta_beta",
            Column::ReMetaSe => "IVW_RE_DL.meta_se",
            Column::ReMetaZ => "IVW_RE_DL.meta_z",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Measurement {
    case: &'static Case,
    column: Column,
    /// Gate quantity, in `unit`.
    error: f64,
    bound: f64,
    unit: &'static str,
    /// `|got - ref| / |ref|`, or the absolute error when the reference is 0.
    rel: f64,
    /// ULP distance in the column's own type (`f64` or `f32`).
    ulps: u64,
}

impl Measurement {
    fn passes(&self) -> bool {
        self.error <= self.bound
    }

    fn ratio(&self) -> f64 {
        if self.error == 0.0 {
            0.0
        } else {
            self.error / self.bound
        }
    }

    fn describe(&self) -> String {
        format!(
            "{} {}: error {:.3e} {} > bound {:.3e} (rel {:.3e}, {} ulp)",
            self.case.id,
            self.column.name(),
            self.error,
            self.unit,
            self.bound,
            self.rel,
            self.ulps
        )
    }
}

fn ordered_f32(x: f32) -> i64 {
    let bits = x.to_bits() as i32;
    i64::from(if bits < 0 { i32::MIN - bits } else { bits })
}

fn ulps_f32(a: f32, b: f32) -> u64 {
    (ordered_f32(a) - ordered_f32(b)).unsigned_abs()
}

fn f64_measurement(
    case: &'static Case,
    column: Column,
    got: f64,
    reference: f64,
    bound: f64,
) -> Measurement {
    Measurement {
        case,
        column,
        error: (got - reference).abs(),
        bound,
        unit: "abs",
        rel: rel_error(got, reference),
        ulps: ulps_f64(got, reference),
    }
}

/// A p-value column: relative against the reference down to
/// [`RELATIVE_P_MIN`], exactly `P_FLOOR` below `P_FLOOR`.
fn p_measurement(
    case: &'static Case,
    column: Column,
    got: f64,
    reference: f64,
    bound: Option<f64>,
) -> Measurement {
    match bound {
        Some(bound) => f64_measurement(case, column, got, reference, bound),
        None => f64_measurement(case, column, got, P_FLOOR, 0.0),
    }
}

/// A written `f32` column against the correctly rounded reference. The bound
/// is one `f32` ULP: if the `f64` value is within one `f32` spacing of the
/// reference (checked per case in `mp_reference_fixture_is_exact_and_covers_classes`),
/// rounding both to `f32` lands them on the same or adjacent grid points.
///
/// A zero reference has no spacing to be within, and any nonzero `f32` is
/// astronomically many ULP from it, so there the gate is absolute: rounding to
/// `f32` grows `|x| <= f64_bound` by at most a factor `1 + 2^-24`, plus half
/// the smallest subnormal.
fn f32_measurement(
    case: &'static Case,
    column: Column,
    got: f32,
    reference: f32,
    f64_bound: f64,
) -> Measurement {
    let ulps = ulps_f32(got, reference);
    let rel = rel_error(f64::from(got), f64::from(reference));
    if reference == 0.0 {
        return Measurement {
            case,
            column,
            error: f64::from(got).abs(),
            bound: f64_bound * (1.0 + f64::from(f32::EPSILON) / 2.0) + 2f64.powi(-150),
            unit: "abs",
            rel,
            ulps,
        };
    }
    Measurement {
        case,
        column,
        error: ulps as f64,
        bound: 1.0,
        unit: "f32 ulp",
        rel,
        ulps,
    }
}

/// Strict per-case bounds, all derived from the reference values.
struct Bounds {
    fe_beta: f64,
    fe_se_rel: f64,
    fe_z: f64,
    fe_p: Option<f64>,
    tau2: f64,
    re_beta: f64,
    re_se_rel: f64,
    re_z: f64,
    re_p: Option<f64>,
    q_p: Option<f64>,
    i2: f64,
}

impl Bounds {
    fn for_case(case: &Case) -> Self {
        let k = case.k();
        let fe_beta = beta_bound(k, 0.0, case.weighted_abs_beta(0.0));
        let fe_se_rel = se_rel_bound(k, 0.0);
        let fe_z = z_bound(fe_beta, fe_se_rel, case.fe.se, case.fe.z);
        let (tau2, q_p, i2) = match &case.het {
            Some(het) => {
                let dq = q_stat_bound(k, het.q_stat, case.sum_w, fe_beta);
                let c = case.dl_c.expect("dl_c for k >= 2");
                (
                    tau2_bound(het.q_stat, het.df, c, dl_c_rel_bound(k), dq),
                    q_p_bound(het, dq),
                    i2_bound(het, dq),
                )
            }
            None => (0.0, None, 0.0),
        };
        let delta = tau2 / case.min_variance(case.tau2);
        let re_beta = beta_bound(k, delta, case.weighted_abs_beta(case.tau2));
        let re_se_rel = se_rel_bound(k, delta);
        let re_z = z_bound(re_beta, re_se_rel, case.re.se, case.re.z);
        Bounds {
            fe_beta,
            fe_se_rel,
            fe_z,
            fe_p: p_bound(case.fe.p, case.fe.z, fe_z),
            tau2,
            re_beta,
            re_se_rel,
            re_z,
            re_p: p_bound(case.re.p, case.re.z, re_z),
            q_p,
            i2,
        }
    }

    /// Every bound by name; `null` where the output must be exactly `P_FLOOR`.
    fn to_json(&self) -> serde_json::Value {
        let finite = |x: f64| {
            assert!(x.is_finite(), "bound {x} does not survive JSON");
            x
        };
        serde_json::json!({
            "fe_beta": finite(self.fe_beta),
            "fe_se_rel": finite(self.fe_se_rel),
            "fe_z": finite(self.fe_z),
            "fe_p": self.fe_p.map(finite),
            "tau2": finite(self.tau2),
            "re_beta": finite(self.re_beta),
            "re_se_rel": finite(self.re_se_rel),
            "re_z": finite(self.re_z),
            "re_p": self.re_p.map(finite),
            "q_p": self.q_p.map(finite),
            "i2": finite(self.i2),
        })
    }
}

const UPDATE_BOUNDS_ENV: &str = "EMPIROAR_UPDATE_MP_BOUNDS_GOLDEN";

fn bounds_golden_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/meta_reference/mp/bounds.json")
}

fn rendered_bounds() -> String {
    let cases: serde_json::Map<String, serde_json::Value> = fixture()
        .cases
        .iter()
        .map(|c| (c.id.clone(), Bounds::for_case(c).to_json()))
        .collect();
    let doc = serde_json::json!({
        "source": "Bounds::for_case in crates/empiroar-gwas/src/meta/mp_reference_tests.rs \
                   over tests/meta_reference/mp/expected.json",
        "regenerate": format!(
            "{UPDATE_BOUNDS_ENV}=1 cargo test -p empiroar-gwas --lib \
             meta::aggregator::mp_reference_tests::bounds_match_the_golden_file"
        ),
        "cases": cases,
    });
    serde_json::to_string_pretty(&doc).expect("bounds render as JSON") + "\n"
}

/// `tests/meta_reference_oracle/meta_oracle/bounds.py` transcribes these
/// bounds for the end-to-end oracle; its `check_golden` evaluates the same
/// cases and must agree with this file, so a change to either side fails
/// until both follow.
#[test]
fn bounds_match_the_golden_file() {
    let path = bounds_golden_path();
    let current = rendered_bounds();
    if std::env::var_os(UPDATE_BOUNDS_ENV).is_some() {
        std::fs::write(&path, &current)
            .unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
        return;
    }
    let golden = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("bounds golden file missing at {}: {e}", path.display()));
    assert!(
        golden == current,
        "Bounds::for_case no longer matches {}. Regenerate it with \
         `{UPDATE_BOUNDS_ENV}=1 cargo test -p empiroar-gwas --lib \
         meta::aggregator::mp_reference_tests::bounds_match_the_golden_file`, then update \
         tests/meta_reference_oracle/meta_oracle/bounds.py until run_oracle.py's bounds \
         check passes.",
        path.display()
    );
}

fn measure(case: &'static Case, c: &Computed, b: &Bounds) -> Vec<Measurement> {
    let mut out = vec![
        f64_measurement(
            case,
            Column::FeBeta,
            c.stages.fe.beta,
            case.fe.beta,
            b.fe_beta,
        ),
        f64_measurement(
            case,
            Column::FeSe,
            c.stages.fe.se,
            case.fe.se,
            b.fe_se_rel * case.fe.se,
        ),
        f64_measurement(case, Column::FeZ, c.stages.fe.z, case.fe.z, b.fe_z),
        p_measurement(case, Column::FeP, c.stages.fe.p, case.fe.p, b.fe_p),
        f64_measurement(case, Column::Tau2, c.tau2, case.tau2, b.tau2),
        f64_measurement(case, Column::ReBeta, c.re.beta, case.re.beta, b.re_beta),
        f64_measurement(
            case,
            Column::ReSe,
            c.re.se,
            case.re.se,
            b.re_se_rel * case.re.se,
        ),
        f64_measurement(case, Column::ReZ, c.re.z, case.re.z, b.re_z),
        p_measurement(case, Column::ReP, c.re.p, case.re.p, b.re_p),
        f32_measurement(
            case,
            Column::FeMetaBeta,
            c.fe_row.meta_beta,
            case.fe.beta_f32,
            b.fe_beta,
        ),
        f32_measurement(
            case,
            Column::FeMetaSe,
            c.fe_row.meta_se,
            case.fe.se_f32,
            b.fe_se_rel * case.fe.se,
        ),
        f32_measurement(
            case,
            Column::FeMetaZ,
            c.fe_row.meta_z,
            case.fe.z_f32,
            b.fe_z,
        ),
        f32_measurement(
            case,
            Column::ReMetaBeta,
            c.re_row.meta_beta,
            case.re.beta_f32,
            b.re_beta,
        ),
        f32_measurement(
            case,
            Column::ReMetaSe,
            c.re_row.meta_se,
            case.re.se_f32,
            b.re_se_rel * case.re.se,
        ),
        f32_measurement(
            case,
            Column::ReMetaZ,
            c.re_row.meta_z,
            case.re.z_f32,
            b.re_z,
        ),
    ];
    if let Some(het) = &case.het {
        out.push(p_measurement(
            case,
            Column::QP,
            c.stages.q_p,
            het.q_p,
            b.q_p,
        ));
        out.push(f64_measurement(case, Column::I2, c.stages.i2, het.i2, b.i2));
    }
    out
}

fn measurements() -> &'static [Measurement] {
    static MEASUREMENTS: OnceLock<Vec<Measurement>> = OnceLock::new();
    MEASUREMENTS.get_or_init(|| {
        computed()
            .iter()
            .flat_map(|(case, c)| measure(case, c, &Bounds::for_case(case)))
            .collect()
    })
}

/// Strict gate for `columns`.
fn assert_gated(columns: &[Column]) {
    let mut checked = 0usize;
    let failures: Vec<String> = measurements()
        .iter()
        .filter(|m| columns.contains(&m.column))
        .inspect(|_| checked += 1)
        .filter(|m| !m.passes())
        .map(Measurement::describe)
        .collect();
    assert!(checked > 0, "no measurements for {columns:?}");
    assert!(
        failures.is_empty(),
        "{} of {checked} measurements exceed their bound:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn fe_matches_mp_reference() {
    assert_gated(&[Column::FeBeta, Column::FeSe, Column::FeZ, Column::FeP]);
}

#[test]
fn re_matches_mp_reference() {
    assert_gated(&[
        Column::Tau2,
        Column::ReBeta,
        Column::ReSe,
        Column::ReZ,
        Column::ReP,
    ]);
}

#[test]
fn heterogeneity_matches_mp_reference() {
    assert_gated(&[Column::QP, Column::I2]);
    for (case, c) in computed() {
        if case.het.is_none() {
            assert_eq!(
                c.stages.status,
                HeterogeneityStatus::UndefinedLowK,
                "{}",
                case.id
            );
            assert!(c.stages.q_p.is_nan() && c.stages.i2.is_nan(), "{}", case.id);
            assert_eq!(c.tau2, 0.0, "{}: k = 1 has tau2 = 0", case.id);
            assert_eq!(
                c.re.beta.to_bits(),
                c.stages.fe.beta.to_bits(),
                "{}",
                case.id
            );
            assert_eq!(c.re.se.to_bits(), c.stages.fe.se.to_bits(), "{}", case.id);
        } else {
            assert_eq!(
                c.stages.status,
                HeterogeneityStatus::Computed,
                "{}",
                case.id
            );
        }
    }
}

fn same_f64(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// The written `f32` columns are within one ULP of the correctly rounded
/// reference, and the written `f64` columns are exactly the `f64` stages the
/// other gates measured.
#[test]
fn written_columns_correctly_rounded() {
    assert_gated(&[
        Column::FeMetaBeta,
        Column::FeMetaSe,
        Column::FeMetaZ,
        Column::ReMetaBeta,
        Column::ReMetaSe,
        Column::ReMetaZ,
    ]);
    for (case, c) in computed() {
        for (row, p) in [(&c.fe_row, c.stages.fe.p), (&c.re_row, c.re.p)] {
            assert_eq!(row.n_studies as usize, case.k(), "{}", case.id);
            assert!(same_f64(row.meta_p_value, p), "{}", case.id);
            assert!(same_f64(row.meta_q, c.stages.q_p), "{}", case.id);
            assert!(same_f64(row.meta_i2, c.stages.i2), "{}", case.id);
            assert_eq!(row.heterogeneity_status, c.stages.status, "{}", case.id);
        }
        assert_eq!(c.fe_row.meta_beta, c.stages.fe.beta as f32, "{}", case.id);
        assert_eq!(c.fe_row.meta_se, c.stages.fe.se as f32, "{}", case.id);
        assert_eq!(c.fe_row.meta_z, c.stages.fe.z as f32, "{}", case.id);
        assert_eq!(c.re_row.meta_beta, c.re.beta as f32, "{}", case.id);
        assert_eq!(c.re_row.meta_se, c.re.se as f32, "{}", case.id);
        assert_eq!(c.re_row.meta_z, c.re.z as f32, "{}", case.id);
    }
}

/// Exact decimal expansion of an `f32`. Every `f32` has at most 149
/// fractional binary digits, hence at most 149 fractional decimal digits, so
/// fixed formatting at 160 places is exact, not rounded.
fn exact_decimal(x: f32) -> String {
    trim_decimal(&format!("{x:.160}"))
}

fn trim_decimal(s: &str) -> String {
    if !s.contains('.') {
        return s.to_string();
    }
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn significant_digits(s: &str) -> usize {
    let mantissa = s.split(['e', 'E']).next().unwrap_or(s);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    digits.trim_start_matches('0').len()
}

/// Smallest `f32` spacing around `x`'s neighbourhood: the gap just below
/// `|x|`, which is the smaller one at a power of two.
fn f32_spacing_below(x: f32) -> f64 {
    let a = x.abs();
    if a == 0.0 {
        return 0.0;
    }
    f64::from(a) - f64::from(f32::from_bits(a.to_bits() - 1))
}

#[test]
fn mp_reference_fixture_is_exact_and_covers_classes() {
    let fx = fixture();
    assert_eq!(
        fx.raw.generator,
        "tests/meta_reference_oracle/refresh_mp_reference.py"
    );
    assert!(fx.raw.dps >= 50, "reference precision {}", fx.raw.dps);
    assert!(fx.raw.significant_digits >= 25);
    assert!(!fx.raw.mpmath_version.is_empty());
    assert_ne!(fx.raw.seed, 0);

    let mut ids = std::collections::BTreeSet::new();
    for (raw, case) in fx.raw.cases.iter().zip(&fx.cases) {
        assert!(ids.insert(case.id.as_str()), "duplicate id {}", case.id);
        assert!(
            (1..=MAX_COHORTS).contains(&case.k()),
            "{}: k = {} outside 1..={MAX_COHORTS}",
            case.id,
            case.k()
        );
        assert_eq!(raw.het.df as usize, case.k() - 1, "{}", case.id);
        for (input, &(beta, se)) in raw.inputs.iter().zip(&case.inputs) {
            assert_eq!(
                exact_decimal(beta),
                trim_decimal(&input.beta),
                "{}",
                case.id
            );
            assert_eq!(exact_decimal(se), trim_decimal(&input.se), "{}", case.id);
            assert!(
                se > 0.0 && se.is_finite() && beta.is_finite(),
                "{}",
                case.id
            );
        }
        let reference_strings = [
            &raw.fe.beta,
            &raw.fe.se,
            &raw.fe.z,
            &raw.fe.p,
            &raw.re.beta,
            &raw.re.se,
            &raw.re.z,
            &raw.re.p,
            &raw.re.tau2,
        ]
        .into_iter()
        .chain(raw.re.dl_c.iter())
        .chain(raw.het.q_stat.iter())
        .chain(raw.het.q_p.iter())
        .chain(raw.het.i2.iter());
        for s in reference_strings {
            let value: f64 = num(s, "reference");
            assert!(
                value == 0.0 || significant_digits(s) >= 25,
                "{}: {s} has fewer than 25 significant digits",
                case.id
            );
        }
        for p in [Some(case.fe.p), Some(case.re.p), case.het.map(|h| h.q_p)]
            .into_iter()
            .flatten()
        {
            assert!(
                !(P_FLOOR..RELATIVE_P_MIN).contains(&p),
                "{}: reference p {p:e} straddles the P_FLOOR switch",
                case.id
            );
        }

        // Precondition of the one-ULP gate on the written columns; a zero
        // reference is gated absolutely instead.
        let b = Bounds::for_case(case);
        for (column, f64_bound, reference) in [
            ("fe.beta", b.fe_beta, case.fe.beta_f32),
            ("fe.se", b.fe_se_rel * case.fe.se, case.fe.se_f32),
            ("fe.z", b.fe_z, case.fe.z_f32),
            ("re.beta", b.re_beta, case.re.beta_f32),
            ("re.se", b.re_se_rel * case.re.se, case.re.se_f32),
            ("re.z", b.re_z, case.re.z_f32),
        ] {
            let spacing = f32_spacing_below(reference);
            assert!(
                reference == 0.0 || f64_bound < spacing,
                "{} {column}: f64 bound {f64_bound:e} is not below the f32 spacing {spacing:e}",
                case.id
            );
        }
    }

    let by_class =
        |class: &str| -> Vec<&Case> { fx.cases.iter().filter(|c| c.class == class).collect() };
    for class in [
        "single_study",
        "random",
        "homogeneous",
        "heterogeneous",
        "heterogeneity_deep_tail",
        "se_spread",
        "identical_betas",
        "zero_beta",
        "extreme_z",
        "p_below_floor",
        "near_cancel",
    ] {
        for scale in ["qt", "binary"] {
            assert!(
                by_class(class).iter().any(|c| c.scale == scale),
                "no {scale} case of class {class}"
            );
        }
    }
    let ks: std::collections::BTreeSet<usize> = fx.cases.iter().map(Case::k).collect();
    for k in [1, 2, 3, 10, 50] {
        assert!(ks.contains(&k), "no case with k = {k}");
    }
    for c in by_class("homogeneous") {
        assert_eq!(c.tau2, 0.0, "{}", c.id);
        assert_eq!(c.het.expect("k >= 2").i2, 0.0, "{}", c.id);
    }
    for c in by_class("heterogeneous") {
        assert!(c.tau2 > 0.0, "{}", c.id);
    }
    assert!(
        by_class("se_spread").iter().any(|c| {
            let ses = c.inputs.iter().map(|&(_, se)| f64::from(se));
            let (lo, hi) = ses.fold((f64::INFINITY, 0.0_f64), |(lo, hi), s| {
                (lo.min(s), hi.max(s))
            });
            hi / lo >= 0.99e6 && c.tau2 > 0.0
        }),
        "no heterogeneous case with an SE ratio of 1e6"
    );
    for c in by_class("identical_betas") {
        assert_eq!(c.het.expect("k >= 2").q_stat, 0.0, "{}", c.id);
    }
    for c in by_class("zero_beta") {
        assert_eq!(c.fe.beta, 0.0, "{}", c.id);
        assert_eq!(c.fe.p, 1.0, "{}", c.id);
    }
    for c in by_class("extreme_z") {
        assert!(
            (1e-300..=1e-298).contains(&c.fe.p),
            "{}: p {:e}",
            c.id,
            c.fe.p
        );
    }
    for c in by_class("p_below_floor") {
        assert!(c.fe.p < P_FLOOR, "{}: p {:e}", c.id, c.fe.p);
    }
    assert!(
        by_class("near_cancel")
            .iter()
            .any(|c| c.fe.beta.abs() <= 1e-4 * c.weighted_abs_beta(0.0)),
        "no near-cancel case loses four digits"
    );
    assert!(
        fx.cases
            .iter()
            .filter_map(|c| c.het)
            .any(|h| h.q_p < 1e-200 && h.q_p >= RELATIVE_P_MIN),
        "no deep-tail Cochran Q p-value"
    );
    assert!(
        fx.cases
            .iter()
            .filter_map(|c| c.het)
            .any(|h| h.q_p < P_FLOOR),
        "no Cochran Q p-value below P_FLOOR, so the q_p floor gate is untested"
    );
}

const REPORT_HEADER: &str = "| n | max rel | median rel | max ulp | median ulp | max error/bound |";

/// One report row: `n`, max and median relative error, max and median ULP,
/// and the worst error-to-bound ratio.
fn summary_cells(ms: &[&Measurement]) -> String {
    let mut rel: Vec<f64> = ms.iter().map(|m| m.rel).collect();
    rel.sort_by(f64::total_cmp);
    let mut ulps: Vec<f64> = ms.iter().map(|m| m.ulps as f64).collect();
    ulps.sort_by(f64::total_cmp);
    let worst = ms.iter().map(|m| m.ratio()).fold(0.0_f64, f64::max);
    format!(
        "| {} | {:.2e} | {:.2e} | {} | {} | {:.3} |",
        ms.len(),
        rel[rel.len() - 1],
        median(&rel),
        ulps[ulps.len() - 1],
        median(&ulps),
        worst,
    )
}

/// A library tail function evaluated at the reference argument rounded to
/// `f64`, against the reference tail, over references at or above
/// [`RELATIVE_P_MIN`]: the worst relative error, and the worst excess over
/// `conditioning`, the relative change that rounding the argument alone can
/// cause. The excess is the library's own error.
struct LibraryAccuracy {
    rel: f64,
    rel_case: &'static str,
    excess: f64,
}

fn library_accuracy(
    samples: impl Iterator<Item = (&'static Case, f64, f64, f64)>,
) -> LibraryAccuracy {
    let mut out = LibraryAccuracy {
        rel: 0.0,
        rel_case: "",
        excess: 0.0,
    };
    for (case, got, reference, conditioning) in samples {
        if reference < RELATIVE_P_MIN {
            continue;
        }
        let rel = rel_error(got, reference);
        if rel > out.rel {
            out.rel = rel;
            out.rel_case = case.id.as_str();
        }
        out.excess = out.excess.max(rel - conditioning);
    }
    out
}

/// Prints the precision report (`--nocapture`): a per-column summary, the
/// accuracy of the two library tails at the reference arguments, the
/// `meta_z` narrowing check, and the per-column, per-class table.
#[test]
fn precision_report() {
    let mut by_column: BTreeMap<Column, Vec<&Measurement>> = BTreeMap::new();
    let mut by_class: BTreeMap<(Column, &str), Vec<&Measurement>> = BTreeMap::new();
    for m in measurements() {
        by_column.entry(m.column).or_default().push(m);
        by_class
            .entry((m.column, m.case.class.as_str()))
            .or_default()
            .push(m);
    }
    let mut report = format!("| column {REPORT_HEADER}\n|---|---|---|---|---|---|---|\n");
    for (column, ms) in &by_column {
        report.push_str(&format!("| {} {}\n", column.name(), summary_cells(ms)));
    }

    let cases = || computed().iter().map(|(case, _)| *case);
    // z parsed to f64 (u|z|) plus fl(|z| / SQRT_2) (2u|z|), through
    // |d ln p / dz| <= |z| + 1; Q parsed to f64 (u Q) through q_p_bound.
    let erfc = library_accuracy(cases().flat_map(|case| {
        [(case.fe.z, case.fe.p), (case.re.z, case.re.p)].map(|(z, p)| {
            let conditioning = ((z.abs() + 1.0) * 3.0 * U * z.abs()).exp_m1();
            (case, normal_two_sided(z), p, conditioning)
        })
    }));
    let gamma = library_accuracy(cases().filter_map(|case| {
        case.het.map(|h| {
            let conditioning =
                q_p_bound(&h, U * h.q_stat).map_or(0.0, |b| b / h.q_p) - GAMMA_UR_BUDGET - U;
            (
                case,
                crate::stats::chi2_sf(h.q_stat, h.df),
                h.q_p,
                conditioning,
            )
        })
    }));
    report.push_str(&format!(
        "\nAt the reference argument rounded to f64: libm::erfc (normal_two_sided) max rel {:.2e} ({}), \
         at most {:.2e} beyond the argument's conditioning; statrs gamma_ur (chi2_sf) max rel {:.2e} ({}), \
         at most {:.2e} beyond it.\n",
        erfc.rel, erfc.rel_case, erfc.excess, gamma.rel, gamma.rel_case, gamma.excess
    ));

    let rows = || {
        computed()
            .iter()
            .flat_map(|(case, c)| [(&c.fe_row, case.fe.z_f32), (&c.re_row, case.re.z_f32)])
    };
    let quotient_mismatch = rows()
        .filter(|(r, _)| r.meta_beta / r.meta_se != r.meta_z)
        .count();
    let quotient_ulps = rows()
        .map(|(r, z)| ulps_f32(r.meta_beta / r.meta_se, z))
        .max()
        .unwrap_or(0);
    report.push_str(&format!(
        "{quotient_mismatch} of {} written rows have meta_z != meta_beta / meta_se in f32; \
         meta_beta / meta_se is up to {quotient_ulps} f32 ulp from the correctly rounded z.\n",
        2 * computed().len()
    ));

    report.push_str(&format!(
        "\n| column | class {REPORT_HEADER}\n|---|---|---|---|---|---|---|---|\n"
    ));
    for ((column, class), ms) in &by_class {
        report.push_str(&format!(
            "| {} | {class} {}\n",
            column.name(),
            summary_cells(ms)
        ));
    }
    println!("\n{report}");
    assert!(!by_class.is_empty());
}
