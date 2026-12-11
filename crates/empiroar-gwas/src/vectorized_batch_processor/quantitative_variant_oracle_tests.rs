//! Oracles for the Q-less QT basis: kernel estimates after a
//! LOCO row drop against a double-double OLS reference that needs no
//! external tool.

use std::sync::Arc;

use croaring::Bitmap;
use ndarray::Array2;

use super::super::quantitative_fit::tests::qt_test_processor;
use super::super::quantitative_fit::{compute_ancestry_specific_residuals, QtMasterResponse};
use super::super::quantitative_group::QtTraitGroup;
use super::tests::{covariate_rows, pack_from_response};
use super::{carrier_moments, qt_estimate, RowsByMaster};
use crate::vectorized_batch_processor::{PhenotypeEligibleCohort, QtAncestryResidual};

/// Double-double (about 106-bit) arithmetic.
#[derive(Clone, Copy, Debug)]
struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    fn of(value: f64) -> Self {
        Self { hi: value, lo: 0.0 }
    }

    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let bb = s - a;
        (s, (a - (s - bb)) + (b - bb))
    }

    fn quick_two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        Self {
            hi: s,
            lo: b - (s - a),
        }
    }

    fn product(a: f64, b: f64) -> Self {
        let p = a * b;
        Self {
            hi: p,
            lo: a.mul_add(b, -p),
        }
    }

    fn to_f64(self) -> f64 {
        self.hi + self.lo
    }
}

impl std::ops::Add for Dd {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        let (s, e) = Self::two_sum(self.hi, other.hi);
        let (t, f) = Self::two_sum(self.lo, other.lo);
        let r = Self::quick_two_sum(s, e + t);
        Self::quick_two_sum(r.hi, r.lo + f)
    }
}

impl std::ops::Neg for Dd {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl std::ops::Sub for Dd {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        self + (-other)
    }
}

impl std::ops::Mul for Dd {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        let p = Self::product(self.hi, other.hi);
        Self::quick_two_sum(p.hi, p.lo + (self.hi * other.lo + self.lo * other.hi))
    }
}

impl std::ops::Div for Dd {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        let q1 = self.hi / other.hi;
        let r = self - other * Self::of(q1);
        let q2 = r.hi / other.hi;
        let r = r - other * Self::of(q2);
        let q3 = r.hi / other.hi;
        Self::quick_two_sum(q1, q2) + Self::of(q3)
    }
}

/// Gaussian elimination with partial pivoting.
fn dd_solve(mut a: Vec<Vec<Dd>>, mut b: Vec<Dd>) -> Vec<Dd> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i][col].hi.abs().total_cmp(&a[j][col].hi.abs()))
            .expect("non-empty");
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let factor = a[row][col] / a[col][col];
            for k in col..n {
                let delta = factor * a[col][k];
                a[row][k] = a[row][k] - delta;
            }
            let delta = factor * b[col];
            b[row] = b[row] - delta;
        }
    }
    let mut x = vec![Dd::ZERO; n];
    for row in (0..n).rev() {
        let acc = a[row][row + 1..]
            .iter()
            .zip(&x[row + 1..])
            .fold(b[row], |acc, (&a_rc, &x_c)| acc - a_rc * x_c);
        x[row] = acc / a[row][row];
    }
    x
}

/// `(beta, se)` of `y ~ X[:, columns] + g` on `rows`, from double-double
/// normal equations, with `n − columns − 1` residual df. Covariate columns
/// are scaled by a power of two near their norm (exact), so the Gram
/// matrix's conditioning is that of the unit-norm design squared, about
/// `1e13` at most here, far inside 106 bits.
fn dd_ols(
    design: &Array2<f64>,
    columns: &[usize],
    rows: &[usize],
    y: &[f64],
    g: &[f64],
) -> (f64, f64) {
    let k = columns.len();
    let regressors: Vec<Vec<f64>> = columns
        .iter()
        .map(|&j| {
            let norm = rows
                .iter()
                .map(|&i| design[[i, j]] * design[[i, j]])
                .sum::<f64>()
                .sqrt();
            let scale = 2f64.powi(-(norm.log2().round() as i32));
            rows.iter().map(|&i| design[[i, j]] * scale).collect()
        })
        .chain(std::iter::once(rows.iter().map(|&i| g[i]).collect()))
        .collect();
    let y: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
    let dot = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .fold(Dd::ZERO, |acc, (&u, &v)| acc + Dd::product(u, v))
    };
    let gram: Vec<Vec<Dd>> = regressors
        .iter()
        .map(|a| regressors.iter().map(|b| dot(a, b)).collect())
        .collect();
    let rhs: Vec<Dd> = regressors.iter().map(|a| dot(a, &y)).collect();
    let mut last = vec![Dd::ZERO; k + 1];
    last[k] = Dd::of(1.0);
    let inv_gg = dd_solve(gram.clone(), last)[k];
    let coef = dd_solve(gram, rhs.clone());
    let fitted = coef
        .iter()
        .zip(&rhs)
        .fold(Dd::ZERO, |acc, (&c, &r)| acc + c * r);
    let rss = dot(&y, &y) - fitted;
    let df = (rows.len() - k - 1) as f64;
    let se = (rss * inv_gg / Dd::of(df)).to_f64().sqrt();
    (coef[k].to_f64(), se)
}

struct Rng(u64);

impl Rng {
    fn new() -> Self {
        Self(0x9E37_79B9_7F4A_7C15)
    }

    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u = self.uniform().max(1e-300);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }

    fn dosage(&mut self, frequency: f64) -> f64 {
        f64::from(u8::from(self.uniform() < frequency))
            + f64::from(u8::from(self.uniform() < frequency))
    }
}

/// One genotype as the carrier walk sees it, plus its dense dosage with
/// missing calls imputed to the mean of the called cohort rows.
struct Genotype {
    name: String,
    homs: Bitmap,
    hets: Bitmap,
    missings: Bitmap,
    dosage: Vec<f64>,
}

impl Genotype {
    /// `missing` calls are imputed to the mean of the called `cohort_rows`.
    fn new(name: &str, mut dosage: Vec<f64>, missings: Bitmap, cohort_rows: &[usize]) -> Self {
        let called: Vec<f64> = cohort_rows
            .iter()
            .filter(|&&i| !missings.contains(i as u32))
            .map(|&i| dosage[i])
            .collect();
        let mean = called.iter().sum::<f64>() / called.len() as f64;
        let mut homs = Bitmap::new();
        let mut hets = Bitmap::new();
        for (i, value) in dosage.iter_mut().enumerate() {
            if missings.contains(i as u32) {
                *value = mean;
            } else if *value == 2.0 {
                homs.add(i as u32);
            } else if *value == 1.0 {
                hets.add(i as u32);
            }
        }
        Self {
            name: name.to_string(),
            homs,
            hets,
            missings,
            dosage,
        }
    }

    /// `(s_gg, gᵀg, kernel estimate)` on the one-trait `group`.
    fn score(
        &self,
        group: &QtTraitGroup,
        rows: RowsByMaster<'_>,
    ) -> (f64, f64, Option<(f64, f64)>) {
        let pack = &group.packs()[0];
        let mut x_t_g = Vec::new();
        let moments = carrier_moments(
            group,
            (&self.homs, &self.hets, &self.missings),
            rows,
            &mut x_t_g,
        );
        let (qtg_norm_sq, _) = pack.transform.norm_sq_and_dot(&x_t_g, &pack.q_y);
        (
            moments.sum_gg - qtg_norm_sq,
            moments.sum_gg,
            qt_estimate(&moments, &x_t_g, pack),
        )
    }
}

/// The residual of `phenotype` fit on every row of `design`, and its pack
/// on `cohort_rows` after subtracting `offsets`.
fn loco_pack(
    preflight: bool,
    design: &Array2<f64>,
    phenotype: &[f64],
    offsets: &[f64],
    cohort_rows: &[usize],
) -> (QtAncestryResidual, QtTraitGroup) {
    let n = design.nrows();
    let all_rows: Vec<usize> = (0..n).collect();
    let fit = compute_ancestry_specific_residuals(
        &qt_test_processor(preflight),
        design,
        phenotype,
        &all_rows,
        "qt",
        "pop",
    )
    .expect("residual fit");
    let qt_present: Bitmap = cohort_rows.iter().map(|&i| i as u32).collect();
    let cohort = PhenotypeEligibleCohort::for_quantitative(
        &empiroar_identity::sample_utils::SampleFilterBuilder::from_sample_count(n as u32),
        &qt_present,
        None,
        |_, _| {},
    );
    let residual = QtAncestryResidual {
        residuals: fit.values,
        residual_scale: 1.0,
        covariate_transform: Arc::new(fit.transform),
        fit_rows: all_rows,
        qt_present,
    };
    let response = QtMasterResponse::from_cohort(&cohort, &residual, Some(offsets), design)
        .expect("pack response");
    let pack = pack_from_response(response, cohort, 1.0);
    (residual, pack)
}

/// `|Δbeta| / max(|beta|, se)` and `|Δse| / se` against the reference.
fn relative_errors(estimate: (f64, f64), reference: (f64, f64)) -> (f64, f64) {
    let (beta, se) = estimate;
    let (ref_beta, ref_se) = reference;
    (
        (beta - ref_beta).abs() / ref_beta.abs().max(ref_se),
        (se - ref_se).abs() / ref_se,
    )
}

/// Oracle for the Q-less basis at k = 20 with a LOCO row drop.
///
/// The design mixes wide scales (age, age²), 0.01-scale normals, binary
/// indicators, a 0/1/2 covariate and a near-copy (`1e-6`) of a normal
/// column; its unit-norm cohort design has κ ≈ 3e6. The LOCO offset tracks a
/// covariate and 10% of the fit rows drop, so the pack refits its
/// transform. Every emitted `(beta, se)` must match a double-double OLS of
/// the pack's `y'` on `[X, g]`. A genotype equal to the 0/1/2 covariate must
/// be skipped; its roundoff `s_gg` depends on the BLAS kernel, so which
/// floor skips it is not asserted here. One that differs from it in a
/// single carrier must still be scored.
#[test]
fn loco_drop_at_twenty_covariates_matches_double_double_ols() {
    let n = 2_000usize;
    let k = 20usize;
    let mut rng = Rng::new();
    let mut design = Array2::<f64>::zeros((n, k));
    for i in 0..n {
        let age = 40.0 + 40.0 * rng.uniform();
        design[[i, 0]] = 1.0;
        design[[i, 1]] = age;
        design[[i, 2]] = age * age;
        design[[i, 3]] = f64::from(u8::from(rng.uniform() < 0.5));
        for j in 4..14 {
            design[[i, j]] = 0.01 * rng.normal();
        }
        for j in 14..18 {
            design[[i, j]] = f64::from(u8::from(rng.uniform() < 0.2));
        }
        design[[i, 18]] = rng.dosage(0.3);
        design[[i, 19]] = design[[i, 4]] * (1.0 + 1e-6 * rng.normal());
    }
    let mut phenotype = vec![0.0; n];
    let mut offsets = vec![0.0; n];
    for i in 0..n {
        let signal: f64 = (1..k).map(|j| design[[i, j]] * 0.01).sum();
        phenotype[i] = signal + 0.5 * design[[i, 3]] + rng.normal();
        offsets[i] = 0.2 * rng.normal() + 5.0 * design[[i, 4]];
    }
    let cohort_rows: Vec<usize> = (0..n).filter(|i| i % 10 != 3).collect();
    let (residual, pack) = loco_pack(false, &design, &phenotype, &offsets, &cohort_rows);
    assert_eq!(
        residual.covariate_transform.rank(),
        k,
        "the near-copy stays above the cutoff"
    );
    assert!(
        !Arc::ptr_eq(&pack.packs()[0].transform, &residual.covariate_transform),
        "a 10% drop refits the transform"
    );

    let mut genotypes = Vec::new();
    for frequency in [0.4, 0.1, 0.01, 0.002] {
        for correlated in [false, true] {
            let mut missing = Bitmap::new();
            let dosage: Vec<f64> = (0..n)
                .map(|i| {
                    if correlated && rng.uniform() < 0.01 {
                        missing.add(i as u32);
                    }
                    let shift = if correlated && design[[i, 4]] > 0.0 {
                        2.0
                    } else {
                        1.0
                    };
                    rng.dosage(frequency * shift)
                })
                .collect();
            let name = format!("f{frequency}_{correlated}");
            genotypes.push(Genotype::new(&name, dosage, missing, &cohort_rows));
        }
    }
    let singleton = cohort_rows[cohort_rows.len() / 2];
    let singleton_dosage = (0..n)
        .map(|i| f64::from(u8::from(i == singleton)))
        .collect();
    genotypes.push(Genotype::new(
        "singleton",
        singleton_dosage,
        Bitmap::new(),
        &cohort_rows,
    ));
    let copy: Vec<f64> = (0..n).map(|i| design[[i, 18]]).collect();
    let flip = cohort_rows
        .iter()
        .copied()
        .find(|&i| copy[i] == 1.0)
        .expect("a het of the 0/1/2 covariate");
    let mut one_flip = copy.clone();
    one_flip[flip] = 0.0;
    let copy = Genotype::new("covariate_copy", copy, Bitmap::new(), &cohort_rows);
    genotypes.push(Genotype::new(
        "covariate_one_flip",
        one_flip,
        Bitmap::new(),
        &cohort_rows,
    ));

    let rows = covariate_rows(&design);
    let (copy_s_gg, copy_gg, copy_estimate) = copy.score(&pack, rows);
    assert!(
        copy_estimate.is_none(),
        "the covariate copy (s_gg = {copy_s_gg:e}, s_gg/gᵀg = {:e}) is skipped",
        copy_s_gg / copy_gg
    );

    let y = &pack.y_by_master(0);
    let all_columns: Vec<usize> = (0..k).collect();
    let (mut worst_beta, mut worst_se) = (0.0_f64, 0.0_f64);
    for genotype in &genotypes {
        let name = &genotype.name;
        let (_, _, estimate) = genotype.score(&pack, rows);
        let estimate = estimate.unwrap_or_else(|| panic!("{name} must be scored"));
        let reference = dd_ols(&design, &all_columns, &cohort_rows, y, &genotype.dosage);
        let (beta_error, se_error) = relative_errors(estimate, reference);
        worst_beta = worst_beta.max(beta_error);
        worst_se = worst_se.max(se_error);
        assert!(
            beta_error < 1e-8 && se_error < 1e-8,
            "{name}: {estimate:?} vs {reference:?} ({beta_error:e}, {se_error:e})"
        );
    }
    eprintln!("k=20 LOCO-drop oracle: max relative beta error {worst_beta:.2e}, se {worst_se:.2e}");
}

/// A column the preflight screened out of the residual fit stays out of a
/// LOCO refit. Column 2 marks one sample, so the screen drops it; that
/// sample stays in the cohort, where readmitting the column would fit it
/// exactly and move every genotype that carries it.
#[test]
fn a_loco_refit_keeps_the_screened_column_out() {
    let n = 800usize;
    let marked = 5usize;
    let mut rng = Rng::new();
    let mut design = Array2::<f64>::zeros((n, 4));
    let mut phenotype = vec![0.0; n];
    let mut offsets = vec![0.0; n];
    for i in 0..n {
        design[[i, 0]] = 1.0;
        design[[i, 1]] = rng.normal();
        design[[i, 2]] = f64::from(u8::from(i == marked));
        design[[i, 3]] = 40.0 + 40.0 * rng.uniform();
        phenotype[i] = 0.3 * design[[i, 1]] + 3.0 * design[[i, 2]] + rng.normal();
        offsets[i] = 0.1 * rng.normal();
    }
    let cohort_rows: Vec<usize> = (0..n).filter(|i| i % 10 != 3).collect();
    assert!(cohort_rows.contains(&marked));
    let (residual, pack) = loco_pack(true, &design, &phenotype, &offsets, &cohort_rows);
    assert_eq!(
        residual.covariate_transform.rank(),
        3,
        "column 2 is screened"
    );
    assert!(!Arc::ptr_eq(
        &pack.packs()[0].transform,
        &residual.covariate_transform
    ));
    assert_eq!(pack.packs()[0].transform.rank(), 3);
    assert!(
        pack.packs()[0]
            .transform
            .row_of_t(2)
            .iter()
            .all(|&value| value == 0.0),
        "the refit transform has a zero row for the screened column"
    );

    let rows = covariate_rows(&design);
    let y = &pack.y_by_master(0);
    for (name, carriers) in [
        (
            "common",
            (0..n)
                .filter(|i| i % 3 == 0 || *i == marked)
                .collect::<Vec<_>>(),
        ),
        ("rare", vec![marked, 17, 40]),
    ] {
        let dosage = (0..n)
            .map(|i| f64::from(u8::from(carriers.contains(&i))))
            .collect();
        let genotype = Genotype::new(name, dosage, Bitmap::new(), &cohort_rows);
        let (_, _, estimate) = genotype.score(&pack, rows);
        let estimate = estimate.unwrap_or_else(|| panic!("{name} must be scored"));
        let reference = dd_ols(&design, &[0, 1, 3], &cohort_rows, y, &genotype.dosage);
        let (beta_error, se_error) = relative_errors(estimate, reference);
        assert!(
            beta_error < 1e-9 && se_error < 1e-9,
            "{name}: {estimate:?} vs {reference:?} without column 2"
        );
    }
}

/// A LOCO drop that removes every member of a batch empties that indicator
/// column on the cohort. The refit loses that direction, so the pack's rank
/// is the slice rank minus one, and its SE uses `n − rank − 1`.
#[test]
fn a_loco_drop_that_empties_a_covariate_lowers_the_rank() {
    let n = 800usize;
    let in_batch = |i: usize| i % 20 == 7;
    let mut rng = Rng::new();
    let mut design = Array2::<f64>::zeros((n, 5));
    let mut phenotype = vec![0.0; n];
    let mut offsets = vec![0.0; n];
    for i in 0..n {
        design[[i, 0]] = 1.0;
        design[[i, 1]] = rng.normal();
        design[[i, 2]] = f64::from(u8::from(in_batch(i)));
        design[[i, 3]] = f64::from(u8::from(rng.uniform() < 0.5));
        design[[i, 4]] = 40.0 + 40.0 * rng.uniform();
        phenotype[i] = 0.3 * design[[i, 1]] + 0.8 * design[[i, 2]] + rng.normal();
        offsets[i] = 0.1 * rng.normal();
    }
    let cohort_rows: Vec<usize> = (0..n).filter(|&i| !in_batch(i)).collect();
    let (residual, pack) = loco_pack(false, &design, &phenotype, &offsets, &cohort_rows);
    assert_eq!(residual.covariate_transform.rank(), 5);
    assert_eq!(
        pack.packs()[0].transform.rank(),
        4,
        "the emptied batch column has no direction"
    );

    let rows = covariate_rows(&design);
    let y = &pack.y_by_master(0);
    let dosage = (0..n).map(|_| rng.dosage(0.2)).collect();
    let genotype = Genotype::new("common", dosage, Bitmap::new(), &cohort_rows);
    let (_, _, estimate) = genotype.score(&pack, rows);
    let estimate = estimate.expect("scored");
    let reference = dd_ols(&design, &[0, 1, 3, 4], &cohort_rows, y, &genotype.dosage);
    let (beta_error, se_error) = relative_errors(estimate, reference);
    assert!(
        beta_error < 1e-9 && se_error < 1e-9,
        "{estimate:?} vs {reference:?} with df n - 4 - 1"
    );
}

/// A genotype `g = c − e_j` one carrier away from a covariate `c` keeps
/// `s_gg = 1 − h_jj`, with `h_jj` the leverage of sample `j`. At n = 500k
/// with a common 0/1/2 covariate that is a ratio near `1e-6` of `gᵀg`, four
/// orders above the floor: the kernel measures it, scores the genotype, and
/// matches the double-double reference. `s_gg = Σg² − ‖Qᵀg‖²` cancels from
/// `gᵀg ≈ 7.5e5` down to about 1, which multiplies roundoff by that ratio
/// (main's materialized basis forms the same difference), so this case is
/// held to `1e-5` rather than the `1e-8` of a well-separated genotype; it
/// measures about `7e-7`.
#[test]
fn a_one_carrier_departure_at_500k_clears_the_residual_variance_floor() {
    let n = 500_000usize;
    let mut rng = Rng::new();
    let mut design = Array2::<f64>::zeros((n, 2));
    let mut phenotype = vec![0.0; n];
    for i in 0..n {
        design[[i, 0]] = 1.0;
        design[[i, 1]] = rng.dosage(0.5);
        phenotype[i] = 0.2 * design[[i, 1]] + rng.normal();
    }
    let rows: Vec<usize> = (0..n).collect();
    let (_, pack) = loco_pack(false, &design, &phenotype, &vec![0.0; n], &rows);
    let flip = rows
        .iter()
        .copied()
        .find(|&i| design[[i, 1]] == 1.0)
        .expect("a het");
    let mut dosage: Vec<f64> = (0..n).map(|i| design[[i, 1]]).collect();
    dosage[flip] = 0.0;
    let genotype = Genotype::new("one_flip", dosage, Bitmap::new(), &rows);
    let (s_gg, gg, estimate) = genotype.score(&pack, covariate_rows(&design));

    let row_j: Vec<f64> = (0..2).map(|c| design[[flip, c]]).collect();
    let leverage: f64 = pack.packs()[0]
        .transform
        .apply_for_test(&row_j)
        .iter()
        .map(|v| v * v)
        .sum();
    assert!(
        (s_gg - (1.0 - leverage)).abs() < 1e-5,
        "s_gg {s_gg} expected 1 - h_jj = {}",
        1.0 - leverage
    );
    let estimate =
        estimate.unwrap_or_else(|| panic!("s_gg/gᵀg = {:e} must clear the floor", s_gg / gg));
    let reference = dd_ols(
        &design,
        &[0, 1],
        &rows,
        &pack.y_by_master(0),
        &genotype.dosage,
    );
    let (beta_error, se_error) = relative_errors(estimate, reference);
    assert!(
        beta_error < 1e-5 && se_error < 1e-5,
        "{estimate:?} vs {reference:?} ({beta_error:e}, {se_error:e})"
    );
}
