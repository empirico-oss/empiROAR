//! Shared inner-loop primitives for logistic IRLS fitters.
//!
//! Both this crate's `logistic_irls` and `empiroar-gwas`'s null-model fitter run
//! the same two operations on every iteration, at pheno-assoc and GWAS cohort
//! scale respectively. They live here so the numerics and the optimizations
//! cannot drift apart between the two fitters.

use ndarray::{ArrayView1, ArrayView2, ArrayViewMut2, Zip};

/// Probability clamp keeping `ln p` and `ln(1 - p)` finite at the boundaries.
const PROBABILITY_CLAMP: f64 = 1e-15;

/// Bernoulli deviance `-2 * sum[y ln p + (1-y) ln(1-p)]`.
///
/// Hot path: this runs once per IRLS iteration plus once per step-halving trial.
/// For a binary `y` one of the two terms is always multiplied by zero, so only
/// one logarithm per row carries information; evaluating both wasted an
/// expensive transcendental (measured 1.5-1.6x on this pass at n=48158,
/// aarch64-apple-darwin). For exact 0/1 the two arms are bit-identical, not
/// merely algebraically equal -- the dropped term is `0.0 * ln(..)` with the
/// clamp keeping that logarithm finite -- so switching a fitter onto this path
/// cannot flip a step-halving accept/reject. Fractional `y` still takes the
/// general path so weighted or proportion responses keep their exact semantics.
#[inline]
pub fn bernoulli_deviance(y: ArrayView1<f64>, p: ArrayView1<f64>) -> f64 {
    let mut acc = 0.0_f64;
    for (&yi, &pi) in y.iter().zip(p.iter()) {
        let pi_safe = pi.clamp(PROBABILITY_CLAMP, 1.0 - PROBABILITY_CLAMP);
        if yi == 1.0 {
            acc += pi_safe.ln();
        } else if yi == 0.0 {
            acc += (1.0 - pi_safe).ln();
        } else {
            acc += yi * pi_safe.ln() + (1.0 - yi) * (1.0 - pi_safe).ln();
        }
    }
    -2.0 * acc
}

/// Fill `wx` with the row-scaled design `W X` (row `i` scaled by `w[i]`).
///
/// Written as row-slice `Zip`s over a caller-owned buffer rather than scalar
/// `[[i, j]]` indexing into a freshly allocated matrix. The design is row-major,
/// so each row is contiguous and the inner `Zip` vectorizes without per-element
/// bounds checks.
///
/// This is on the IRLS hot path -- once per iteration, plus once more for the
/// final Fisher information. Profiling the pheno-assoc cohort shape (n=48158,
/// k=10) showed the naive form costing several times the `X'WX` dgemm it feeds,
/// i.e. the per-iteration allocation and scalar indexing dominated the actual
/// arithmetic. Isolating the fill alone measures ~1.7x faster than
/// allocate-and-scalar-index on aarch64-apple-darwin; the larger end-to-end win
/// comes from the allocation leaving the loop entirely.
///
/// Because the buffer is caller-owned, one allocation serves every iteration of
/// a fit. Each call fully overwrites `wx`, so a stale buffer is safe to reuse.
#[inline]
pub fn fill_weighted_design(mut wx: ArrayViewMut2<f64>, x: ArrayView2<f64>, w: ArrayView1<f64>) {
    Zip::from(wx.rows_mut())
        .and(x.rows())
        .and(w)
        .for_each(|mut wx_row, x_row, &wi| {
            Zip::from(&mut wx_row).and(x_row).for_each(|out, &xv| {
                *out = xv * wi;
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array1, Array2};

    /// For exact 0/1 the fast path is not merely close to the general form, it
    /// is bit-identical: the dropped term is `0.0 * ln(..)`, and the clamp keeps
    /// that logarithm finite so the product is exactly `+0.0` and the surviving
    /// `1.0 * ln(..)` is exact. Asserting bit equality (rather than a
    /// tolerance) is what lets callers switch to this path with no risk of
    /// flipping a step-halving accept/reject, which compares deviances with
    /// only a 1e-12 relative slack.
    #[test]
    fn binary_fast_path_is_bit_identical_to_general_expression() {
        let p = Array1::from(vec![
            0.0,
            1e-16,
            1e-15,
            0.01,
            0.25,
            0.5,
            0.75,
            0.99,
            1.0 - 1e-16,
            1.0,
        ]);
        for &yi in &[0.0_f64, 1.0] {
            let y = Array1::from_elem(p.len(), yi);
            assert_eq!(
                bernoulli_deviance(y.view(), p.view()),
                general_form(y.view(), p.view()),
                "y={yi} must be bit-identical between the fast and general arms"
            );
        }
    }

    /// Mixed 0/1 responses are the production case; the accumulation order is
    /// identical between arms, so bit equality holds for the whole sum too.
    #[test]
    fn mixed_binary_response_is_bit_identical() {
        let y = array![1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        let p = array![0.9, 0.2, 1e-15, 0.51, 1.0 - 1e-15, 0.4];
        assert_eq!(
            bernoulli_deviance(y.view(), p.view()),
            general_form(y.view(), p.view())
        );
    }

    /// Fractional responses must not silently take a binary arm.
    #[test]
    fn fractional_response_uses_general_expression() {
        let y = array![0.0, 0.3, 0.5, 1.0 - 1e-13, 1.0];
        let p = array![0.1, 0.4, 0.5, 0.6, 0.9];
        approx::assert_relative_eq!(
            bernoulli_deviance(y.view(), p.view()),
            general_form(y.view(), p.view()),
            max_relative = 1e-12
        );
    }

    fn general_form(y: ArrayView1<f64>, p: ArrayView1<f64>) -> f64 {
        let mut acc = 0.0;
        for (&yi, &pi) in y.iter().zip(p.iter()) {
            let ps = pi.clamp(PROBABILITY_CLAMP, 1.0 - PROBABILITY_CLAMP);
            acc += yi * ps.ln() + (1.0 - yi) * (1.0 - ps).ln();
        }
        -2.0 * acc
    }

    #[test]
    fn weighted_design_scales_each_row_by_its_weight() {
        let x = Array2::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let w = array![0.5, 2.0, 0.0];
        let mut wx = Array2::<f64>::from_elem((3, 2), f64::NAN);

        fill_weighted_design(wx.view_mut(), x.view(), w.view());

        assert_eq!(wx, array![[0.5, 1.0], [6.0, 8.0], [0.0, 0.0]]);
    }

    /// The buffer is reused across iterations, so a refill must fully overwrite
    /// stale values rather than accumulate into them.
    #[test]
    fn weighted_design_refill_overwrites_previous_contents() {
        let x = Array2::from_shape_vec((2, 2), vec![1.0, 1.0, 1.0, 1.0]).unwrap();
        let mut wx = Array2::<f64>::zeros((2, 2));

        fill_weighted_design(wx.view_mut(), x.view(), array![3.0, 3.0].view());
        fill_weighted_design(wx.view_mut(), x.view(), array![1.0, 1.0].view());

        assert_eq!(wx, array![[1.0, 1.0], [1.0, 1.0]]);
    }
}
