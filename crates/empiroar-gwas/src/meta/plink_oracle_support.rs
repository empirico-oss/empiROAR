//! Fixture plumbing and PLINK 1.9 `.meta` printer emulation shared by the qt
//! (`plink_oracle_tests`) and binary (`plink_oracle_binary_tests`) oracles.
//!
//! The printer rules are observed behaviour of the released binary on inputs
//! we construct, asserted by
//! `tests/meta_reference_oracle/measure_plink_meta_precision.py`:
//!
//! - `BETA`, `BETA(R)`, `OR`, `OR(R)` and `Q` are `%.4f`, `I` is `%.2f`, `P`
//!   and `P(R)` are `%.4g`, columns right-aligned to the header widths.
//! - A 4-decimal effect `4e-14 * 10^(d - 1)` from a 5th-decimal midpoint
//!   (`d` integer digits) prints as that midpoint rounded half-even, not
//!   correctly rounded; one `1e-13 * 10^(d - 1)` from it prints correctly
//!   rounded, and from `1e5` the print is correctly rounded. Offsets in
//!   between were not probed. [`fixed4_accepts`] accepts the half-even form
//!   only inside [`tie_window`]. This was not observed for `Q`, `I` or `P` on
//!   the probed inputs; those are compared exactly.
//! - `P` is printed into the subnormal range and is `0` from `z = 37.65`.
//!   empiroar clamps to `P_FLOOR`, so a PLINK `P` below
//!   `P_FLOOR` is checked as "ours is exactly `P_FLOOR`".

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::entities::RegressionType;
use crate::meta::contribution::MetaContribution;
use crate::stats::P_FLOOR;

pub(super) const N_COHORTS: usize = 6;

pub(super) fn reference_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/meta_reference")
        .join(relative)
}

pub(super) fn read_required(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| {
        panic!(
            "PLINK oracle fixture missing or unreadable at {}: {e}",
            path.display()
        )
    })
}

fn header_index(header: &str) -> BTreeMap<&str, usize> {
    header
        .split_whitespace()
        .enumerate()
        .map(|(i, name)| (name, i))
        .collect()
}

/// One variant across the cohorts that carry it, in cohort order, exactly as
/// PLINK read it from the cohort files.
#[derive(Debug)]
pub(super) struct Variant {
    pub(super) snp: String,
    pub(super) chrom: String,
    pub(super) bp: String,
    pub(super) a1: String,
    pub(super) a2: String,
    pub(super) contributions: Vec<MetaContribution>,
}

impl Variant {
    pub(super) fn k(&self) -> usize {
        self.contributions.len()
    }

    /// `(beta, se)` per cohort as `f64`, for the error bounds.
    pub(super) fn inputs(&self) -> Vec<(f64, f64)> {
        self.contributions
            .iter()
            .map(|c| (f64::from(c.beta), f64::from(c.se)))
            .collect()
    }
}

fn exact_f32(text: &str, what: &str) -> f32 {
    let wide: f64 = text
        .parse()
        .unwrap_or_else(|e| panic!("{what} parse {text:?}: {e}"));
    let narrow = wide as f32;
    assert!(
        f64::from(narrow) == wide,
        "{what} {text:?} is not exact in f32; PLINK and empiroar would pool different numbers"
    );
    narrow
}

/// Parse `cohort1{suffix}` .. `cohort6{suffix}` under `dir` into variants.
///
/// The cohort text is the only input: PLINK parsed these same strings, so a
/// JSON sidecar of betas would skip exactly the step whose agreement this
/// oracle relies on. `effect_to_beta` maps the effect column's text to the
/// `f64` log-scale effect, which must be exact in `f32` for both tools to
/// pool the same number.
pub(super) fn load_variants(
    dir: &str,
    suffix: &str,
    effect_column: &str,
    regression_type: RegressionType,
    effect_to_beta: fn(&str) -> f64,
) -> BTreeMap<String, Variant> {
    let mut variants: BTreeMap<String, Variant> = BTreeMap::new();
    for cohort in 0..N_COHORTS {
        let path = reference_path(&format!("{dir}cohort{}{suffix}", cohort + 1));
        let raw = read_required(&path);
        let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
        let idx = header_index(lines.next().expect("empty cohort file"));
        let col = |name: &str| {
            *idx.get(name)
                .unwrap_or_else(|| panic!("{} has no {name} column", path.display()))
        };
        let [chr_i, snp_i, bp_i, a1_i, a2_i, test_i, n_i, effect_i, se_i] = [
            "CHR",
            "SNP",
            "BP",
            "A1",
            "A2",
            "TEST",
            "NMISS",
            effect_column,
            "SE",
        ]
        .map(col);
        for line in lines {
            let t: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(
                t.len(),
                idx.len(),
                "malformed row in {}: {line}",
                path.display()
            );
            assert_eq!(t[test_i], "ADD", "{}: non-ADD row {line}", path.display());
            let beta = effect_to_beta(t[effect_i]);
            let beta_f32 = beta as f32;
            assert!(
                f64::from(beta_f32) == beta,
                "{} {}: {effect_column} {} gives log-scale effect {beta:e}, not exact in f32",
                path.display(),
                t[snp_i],
                t[effect_i]
            );
            let contribution = MetaContribution {
                cohort_idx: cohort as u16,
                beta: beta_f32,
                se: exact_f32(t[se_i], "SE"),
                n_samples: t[n_i].parse().expect("NMISS"),
                n_cases: 0,
                n_controls: 0,
                n_alt_alleles: 0,
                n_ref_alleles: 0,
                regression_type: regression_type.clone(),
                min_cell_count: 0,
            };
            let variant = variants
                .entry(t[snp_i].to_string())
                .or_insert_with(|| Variant {
                    snp: t[snp_i].to_string(),
                    chrom: t[chr_i].to_string(),
                    bp: t[bp_i].to_string(),
                    a1: t[a1_i].to_string(),
                    a2: t[a2_i].to_string(),
                    contributions: Vec::new(),
                });
            assert_eq!(
                [&variant.chrom, &variant.bp, &variant.a1, &variant.a2],
                [t[chr_i], t[bp_i], t[a1_i], t[a2_i]],
                "{}: cohorts disagree on locus or alleles",
                variant.snp
            );
            variant.contributions.push(contribution);
        }
    }
    variants
}

/// A PLINK `.meta` file: the header line and every row's line and fields,
/// keyed by SNP.
pub(super) struct MetaFile {
    pub(super) header: String,
    pub(super) columns: Vec<String>,
    pub(super) rows: BTreeMap<String, MetaLine>,
}

pub(super) struct MetaLine {
    pub(super) line: String,
    pub(super) fields: Vec<String>,
}

impl MetaFile {
    pub(super) fn read(relative: &str) -> Self {
        let path = reference_path(relative);
        let raw = read_required(&path);
        let mut lines = raw.lines();
        let header = lines.next().expect("empty .meta").to_string();
        let columns: Vec<String> = header.split_whitespace().map(str::to_string).collect();
        let snp_i = columns
            .iter()
            .position(|c| c == "SNP")
            .expect(".meta has no SNP column");
        let mut rows = BTreeMap::new();
        for line in lines {
            let fields: Vec<String> = line.split_whitespace().map(str::to_string).collect();
            assert_eq!(fields.len(), columns.len(), "malformed .meta row: {line}");
            let previous = rows.insert(
                fields[snp_i].clone(),
                MetaLine {
                    line: line.to_string(),
                    fields,
                },
            );
            assert!(previous.is_none(), "duplicate .meta row: {line}");
        }
        Self {
            header,
            columns,
            rows,
        }
    }

    pub(super) fn column(&self, name: &str) -> usize {
        self.columns
            .iter()
            .position(|c| c == name)
            .unwrap_or_else(|| panic!(".meta has no {name} column"))
    }

    pub(super) fn field(&self, snp: &str, name: &str) -> &str {
        &self.rows[snp].fields[self.column(name)]
    }
}

/// The `.meta` line layout: `CHR BP SNP A1 A2 N P P(R) <effect> <effect>(R) Q I`.
pub(super) fn render_line(fields: &[&str]) -> String {
    let [chr, bp, snp, a1, a2, n, p, p_r, e, e_r, q, i] = fields else {
        panic!("a .meta line has 12 fields, got {}", fields.len());
    };
    format!(
        "{chr:>4} {bp:>11} {snp:>14} {a1:>3} {a2:>3} {n:>3} {p:>11} {p_r:>11} \
         {e:>7} {e_r:>7} {q:>7} {i:>7}"
    )
}

/// `%.4f`, correctly rounded (Rust formats the exact binary value, as glibc
/// does, half-even on exact ties).
pub(super) fn fixed4(x: f64) -> String {
    format!("{x:.4}")
}

/// `%.4g`: four significant digits, exponential when the exponent is below
/// `-4` or at least `4`, trailing zeros removed, two-digit exponent minimum.
pub(super) fn general4(x: f64) -> String {
    if x == 0.0 {
        return "0".to_string();
    }
    let sci = format!("{x:.3e}");
    let (mantissa, exponent) = sci.split_once('e').expect("{:e} has an exponent");
    let exponent: i32 = exponent.parse().expect("exponent");
    if !(-4..4).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!(
            "{}e{sign}{:02}",
            strip_zeros(mantissa),
            exponent.unsigned_abs()
        );
    }
    strip_zeros(&format!("{x:.*}", (3 - exponent) as usize)).to_string()
}

fn strip_zeros(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

/// Distance from a 5th-decimal midpoint `m` within which a printed half-even
/// form is accepted: `1e-13 * 10^max(0, floor(log10 |m|))`, the smallest
/// offset at which PLINK was observed to print correctly rounded. Inside it
/// the correctly rounded form is accepted too, since the boundary between
/// the two offsets probed (`4e-14` and `1e-13` times `10^(d - 1)`) is unknown.
pub(super) fn tie_window(m: f64) -> f64 {
    1e-13 * 10f64.powi(m.abs().log10().floor().max(0.0) as i32)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Accept {
    Exact,
    Tie,
    PFloor,
}

/// Whether PLINK's 4-decimal effect field `printed` is what PLINK prints for
/// the double `x`.
pub(super) fn fixed4_accepts(printed: &str, x: f64) -> Option<Accept> {
    if printed == fixed4(x) {
        return Some(Accept::Exact);
    }
    if x.abs() >= 1e5 {
        return None;
    }
    let below = (x * 1e4).floor();
    let midpoint = (below + 0.5) / 1e4;
    if (x - midpoint).abs() > tie_window(midpoint) {
        return None;
    }
    let even = if below.rem_euclid(2.0) == 0.0 {
        below
    } else {
        below + 1.0
    };
    let units = even.abs() as u64;
    let half_even = format!(
        "{}{}.{:04}",
        if midpoint < 0.0 { "-" } else { "" },
        units / 10_000,
        units % 10_000
    );
    (printed == half_even).then_some(Accept::Tie)
}

/// What empiroar has for one `.meta` field.
pub(super) enum Ours {
    /// Must equal PLINK's text byte for byte (`CHR`, `N`, `Q`, `I`, `NA`, ...).
    Text(String),
    /// A 4-decimal effect, compared with [`fixed4_accepts`].
    Effect(f64),
    /// A p-value, `%.4g` exactly, or exactly `P_FLOOR` where PLINK prints a
    /// value below it.
    P(f64),
}

pub(super) fn text_or_na(value: Option<f64>, render: fn(f64) -> String) -> Ours {
    Ours::Text(
        value
            .filter(|v| v.is_finite())
            .map_or("NA".to_string(), render),
    )
}

/// `Q` (Cochran Q p-value, `%.4f`) and `I` (`%.2f`) fields; `NA` below `k = 2`.
pub(super) fn heterogeneity_fields(q_p: f64, i2: f64) -> [Ours; 2] {
    [
        text_or_na(Some(q_p), |q| format!("{q:.4}")),
        text_or_na(Some(i2), |i| format!("{i:.2}")),
    ]
}

fn accept(ours: &Ours, printed: &str) -> Option<Accept> {
    match ours {
        Ours::Text(text) => (text == printed).then_some(Accept::Exact),
        Ours::Effect(x) => fixed4_accepts(printed, *x),
        Ours::P(p) => {
            let plink: f64 = printed
                .parse()
                .unwrap_or_else(|e| panic!("P parse {printed:?}: {e}"));
            if plink < P_FLOOR {
                (*p == P_FLOOR).then_some(Accept::PFloor)
            } else {
                (general4(*p) == printed).then_some(Accept::Exact)
            }
        }
    }
}

#[derive(Debug, Default, Clone)]
pub(super) struct ColumnTally {
    pub(super) fields: usize,
    pub(super) exact: usize,
    pub(super) tie: usize,
    pub(super) p_floor: usize,
}

/// Per-column outcome of comparing every row with PLINK's.
pub(super) struct Tier2 {
    pub(super) columns: Vec<(String, ColumnTally)>,
    /// `(snp, column, printed)` of every [`Accept::Tie`].
    pub(super) ties: Vec<(String, String, String)>,
    pub(super) mismatches: Vec<String>,
}

impl Tier2 {
    pub(super) fn tally(&self, column: &str) -> &ColumnTally {
        &self
            .columns
            .iter()
            .find(|(name, _)| name == column)
            .unwrap_or_else(|| panic!("no column {column}"))
            .1
    }

    pub(super) fn report(&self, title: &str) -> String {
        let mut out = format!(
            "{title}\n| column | fields | exact | tie accepts | P_FLOOR (PLINK < 1e-308) |\n\
             | --- | --- | --- | --- | --- |\n"
        );
        for (name, t) in &self.columns {
            out += &format!(
                "| {name} | {} | {} | {} | {} |\n",
                t.fields, t.exact, t.tie, t.p_floor
            );
        }
        out += &format!("mismatches: {}\n", self.mismatches.len());
        out
    }
}

/// Compare every PLINK row with the matching row of `ours` (SNP -> the 12
/// fields in `.meta` order). Each PLINK line must also be exactly the
/// [`render_line`] of its own fields, so field equality is line equality.
pub(super) fn compare_with_plink(meta: &MetaFile, ours: &BTreeMap<String, Vec<Ours>>) -> Tier2 {
    let mut columns: Vec<(String, ColumnTally)> = meta
        .columns
        .iter()
        .map(|c| (c.clone(), ColumnTally::default()))
        .collect();
    let mut ties = Vec::new();
    let mut mismatches = Vec::new();
    let header: Vec<&str> = meta.columns.iter().map(String::as_str).collect();
    if render_line(&header) != meta.header {
        mismatches.push(format!("header layout: {:?}", meta.header));
    }
    for snp in ours.keys().filter(|s| !meta.rows.contains_key(*s)) {
        mismatches.push(format!("{snp}: empiroar row missing from plink.meta"));
    }
    for (snp, row) in &meta.rows {
        let Some(fields) = ours.get(snp) else {
            mismatches.push(format!("{snp}: PLINK row missing from empiroar output"));
            continue;
        };
        let printed: Vec<&str> = row.fields.iter().map(String::as_str).collect();
        if render_line(&printed) != row.line {
            mismatches.push(format!("{snp}: PLINK line layout differs: {:?}", row.line));
        }
        for ((name, tally), (field, text)) in columns.iter_mut().zip(fields.iter().zip(&printed)) {
            tally.fields += 1;
            match accept(field, text) {
                Some(Accept::Exact) => tally.exact += 1,
                Some(Accept::Tie) => {
                    tally.tie += 1;
                    ties.push((snp.clone(), name.clone(), text.to_string()));
                }
                Some(Accept::PFloor) => tally.p_floor += 1,
                None => mismatches.push(format!(
                    "{snp} {name}: PLINK {text:?}, empiroar {}",
                    match field {
                        Ours::Text(t) => format!("{t:?}"),
                        Ours::Effect(x) => format!("{x:e} ({:?})", fixed4(*x)),
                        Ours::P(p) => format!("{p:e} ({:?})", general4(*p)),
                    }
                )),
            }
        }
    }
    Tier2 {
        columns,
        ties,
        mismatches,
    }
}

#[test]
fn printer_emulation_matches_c_formatting() {
    for (x, want) in [
        (0.0, "0"),
        (0.5, "0.5"),
        (1.0, "1"),
        (0.0001234, "0.0001234"),
        (0.00001234, "1.234e-05"),
        (1.0824e-5, "1.082e-05"),
        (2e-309, "2e-309"),
        (6.984e-310, "6.984e-310"),
        (0.99995, "1"),
        (12345.0, "1.234e+04"),
        (1e-100, "1e-100"),
        (9.99996e-5, "0.0001"),
    ] {
        assert_eq!(general4(x), want, "%.4g of {x:e}");
    }
    assert_eq!(fixed4(-1e-9), "-0.0000");
    assert_eq!(fixed4(131072.375), "131072.3750");
    assert_eq!(fixed4_accepts("0.0312", 0.03125), Some(Accept::Exact));
    assert_eq!(fixed4_accepts("0.0312", 0.03125 + 1e-15), Some(Accept::Tie));
    assert_eq!(
        fixed4_accepts("0.0313", 0.03125 + 1e-15),
        Some(Accept::Exact)
    );
    assert_eq!(fixed4_accepts("0.0312", 0.03125 + 2e-13), None);
    assert_eq!(
        fixed4_accepts("-0.0000", -0.00005 - 1e-16),
        Some(Accept::Tie)
    );
    assert_eq!(
        render_line(&["1", "10000", "q001", "A", "G", "1", "0.5", "0.5", "0.0272", "0.0272", "NA", "NA"]),
        "   1       10000           q001   A   G   1         0.5         0.5  0.0272  0.0272      NA      NA"
    );
}
