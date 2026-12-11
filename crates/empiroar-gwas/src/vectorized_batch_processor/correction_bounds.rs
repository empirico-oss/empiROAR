//! Expected-cell helpers for the Fisher fallback.
//!
//! The score path asks [`super::fisher_fallback::FisherFallback`] after a
//! correction gate is open. Both ceilings read
//! [`crate::entities::BinaryContingencyTable::minor_allele_count`] from the
//! emitted table. Called min cell count is not an input.

/// `floor(expected * 1e6)` back to a fixed six-decimal string.
pub(crate) fn format_emcc_bits(bits: u64) -> String {
    let micros = bits / 1_000_000;
    let frac = bits % 1_000_000;
    format!("{micros}.{frac:06}")
}

/// Expected minimum allele cell of the called 2x2 under independence, kept
/// as the ratio `numerator / n` so a ceiling compares without rounding.
///
/// The case arm holds `2K` alleles and the table holds `2N`. `A` is the ALT
/// allele count and `R = 2N - A`. The four expected cells are `2K*A/(2N)`,
/// `2K*R/(2N)`, `2(N-K)*A/(2N)`, and `2(N-K)*R/(2N)`. The minimum is
/// `min(K, N-K) * min(A, R) / N`. Prevalence above 50% swaps which arm is
/// scarce, so the same allele count gives the same expected minimum. `N = 0`
/// is 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpectedMinCell {
    numerator: u64,
    n: u64,
}

impl ExpectedMinCell {
    #[inline]
    pub(crate) fn of(n: u32, n_cases: u32, n_alt_alleles: u32) -> Self {
        let n = u64::from(n);
        let n_cases = u64::from(n_cases).min(n);
        let alt = u64::from(n_alt_alleles).min(n.saturating_mul(2));
        let scarce_arm = n_cases.min(n - n_cases);
        let scarce_allele = alt.min(n.saturating_mul(2) - alt);
        Self {
            numerator: scarce_arm * scarce_allele,
            n,
        }
    }

    #[inline]
    pub(crate) fn value(self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.numerator as f64 / self.n as f64
        }
    }

    /// `value() <= bound`, compared as `numerator <= bound * n`. The
    /// numerator is exact in `f64` below 2^53; `bound * n` is exact for an
    /// integer bound such as the default 3, so that boundary has no rounding.
    /// A fractional bound rounds `bound * n` once. `bound` must be finite.
    #[inline]
    pub(crate) fn at_most(self, bound: f64) -> bool {
        debug_assert!(bound.is_finite(), "EMCC ceiling must be finite: {bound}");
        (self.numerator as f64) <= bound * self.n as f64
    }
}

/// [`ExpectedMinCell::value`] of a table's counts.
#[cfg(test)]
pub(crate) fn expected_min_cell_count(n: u32, n_cases: u32, n_alt_alleles: u32) -> f64 {
    ExpectedMinCell::of(n, n_cases, n_alt_alleles).value()
}

#[inline]
pub(crate) fn emcc_bits(expected: f64) -> u64 {
    if !expected.is_finite() || expected <= 0.0 {
        return 0;
    }
    (expected * 1_000_000.0).floor() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 200 samples, 40 cases (20%), 30 ALT alleles.
    /// Allele cells: 6, 74, 24, 296. EMCC = 6.
    /// 160 cases (80%) swaps the scarce arm and gives the same 6.
    #[test]
    fn expected_min_cell_is_symmetric_across_50_percent_prevalence() {
        let low = expected_min_cell_count(200, 40, 30);
        let high = expected_min_cell_count(200, 160, 30);
        assert!((low - 6.0).abs() < 1e-12, "20% prevalence EMCC {low}");
        assert!((high - 6.0).abs() < 1e-12, "80% prevalence EMCC {high}");
        assert!((expected_min_cell_count(200, 40, 370) - 6.0).abs() < 1e-12);
        assert_eq!(expected_min_cell_count(0, 0, 0), 0.0);
        assert_eq!(emcc_bits(low), 6_000_000);
        assert_eq!(format_emcc_bits(emcc_bits(0.4)), "0.400000");
    }
}
