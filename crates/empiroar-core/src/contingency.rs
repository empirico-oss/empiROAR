//! Statistics derived from a 2x2 contingency table, and from its allele totals.
//!
//! # Why this is in `empiroar-core`
//!
//! Two layers need the same answer from the same four cell counts, and they
//! cannot see each other. The summary-statistic reader in `empiroar-sumstats`
//! fills a missing Fisher's exact standard error from the cells. Meta-analysis
//! in `empiroar-gwas` does not: a Fisher's exact row with no stored standard
//! error is pooled from its own chi-square or p-value. `empiroar-sumstats`
//! deliberately does not depend on `empiroar-gwas` (that crate carries BLAS/MKL
//! and sits above the ingestion layer), so a formula living in either one would
//! have to be duplicated into the other.
//!
//! The same split applies to allele frequency. GWAS writes `aaf` from the row's
//! allele totals, conditional analysis derives AAF and MAF from the same totals,
//! and sumstats derives effect-allele frequency from the counts it already
//! projected. One formula here is the only derivation all three can share.
//!
//! This crate is a leaf — it has no path dependencies — so it is the one place
//! both can reach. A duplicated `1/a + 1/b + 1/c + 1/d` that drifts on one side
//! would make a summary-statistic weight and an MR weight disagree for reasons
//! nobody could see from either call site.

/// Log-odds-ratio standard error from a 2x2 table.
///
/// `SE(ln OR) = sqrt(1/a + 1/b + 1/c + 1/d)`. When any cell is zero the
/// Haldane-Anscombe correction adds `0.5` to all four cells before the sum, which
/// keeps the estimate finite for sparse tables. Returns `None` when the table is
/// degenerate (all cells zero, i.e. a quantitative or empty row) since no
/// odds-ratio SE is defined there.
///
/// Cells map to the 2x2 contingency table as:
/// `a = alt_cases`, `b = alt_controls`, `c = ref_cases`, `d = ref_controls`.
///
/// # Why this returns `f64`
///
/// The arithmetic is `f64` throughout regardless of what the caller stores.
/// `empiroar-sumstats` keeps standard errors as `f64` because every estimator
/// downstream of it does. Returning the wider type lets a caller that stores
/// `f32` narrow once at its own call site.
pub fn log_or_se(
    n_alt_cases: u32,
    n_alt_controls: u32,
    n_ref_cases: u32,
    n_ref_controls: u32,
) -> Option<f64> {
    if n_alt_cases == 0 && n_alt_controls == 0 && n_ref_cases == 0 && n_ref_controls == 0 {
        return None;
    }
    let (mut a, mut b, mut c, mut d) = (
        n_alt_cases as f64,
        n_alt_controls as f64,
        n_ref_cases as f64,
        n_ref_controls as f64,
    );
    let has_zero_cell = a == 0.0 || b == 0.0 || c == 0.0 || d == 0.0;
    if has_zero_cell {
        a += 0.5;
        b += 0.5;
        c += 0.5;
        d += 0.5;
    }
    let variance = 1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d;
    let se = variance.sqrt();
    if se.is_finite() && se > 0.0 {
        Some(se)
    } else {
        None
    }
}

/// ALT allele frequency `alt / (alt + reference)`; `None` when no allele was observed.
///
/// The sum is widened to `u64` first: two `u32::MAX` counts overflow `u32`, and
/// `0/0` is unknown rather than zero. Callers that store `f32` narrow once at
/// the column.
#[inline]
pub fn allele_frequency(alt: u32, reference: u32) -> Option<f64> {
    let total = u64::from(alt) + u64::from(reference);
    (total > 0).then(|| f64::from(alt) / total as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_or_se_matches_hand_computed_value() {
        // a=10, b=20, c=30, d=40 -> 1/10+1/20+1/30+1/40 = 0.2083333...
        // sqrt(0.2083333) = 0.4564354...
        let se = log_or_se(10, 20, 30, 40).expect("finite");
        assert!((se - 0.4564354).abs() < 1e-6, "got {se}");
    }

    #[test]
    fn log_or_se_applies_haldane_on_zero_cell() {
        // a=0 triggers +0.5 on all cells: 0.5, 20.5, 30.5, 40.5
        // 1/0.5 + 1/20.5 + 1/30.5 + 1/40.5 = 2 + 0.048780 + 0.032787 + 0.024691
        //   = 2.106258; sqrt = 1.451295
        let se = log_or_se(0, 20, 30, 40).expect("finite");
        assert!((se - 1.451295).abs() < 1e-5, "got {se}");
    }

    #[test]
    fn log_or_se_rejects_all_zero_cells() {
        assert!(log_or_se(0, 0, 0, 0).is_none());
    }

    #[test]
    fn allele_frequency_matches_hand_computed_value() {
        // 6 alt + 8 reference = 14 alleles; 6/14.
        let frequency = allele_frequency(6, 8).expect("alleles observed");
        assert!((frequency - 6.0 / 14.0).abs() < 1e-15, "got {frequency}");
    }

    #[test]
    fn allele_frequency_is_none_without_alleles() {
        assert!(allele_frequency(0, 0).is_none());
    }

    #[test]
    fn allele_frequency_does_not_overflow_at_u32_max() {
        // Summing the counts in u32 overflows; the frequency is 0.5.
        let frequency = allele_frequency(u32::MAX, u32::MAX).expect("alleles observed");
        assert!((frequency - 0.5).abs() < 1e-15, "got {frequency}");
    }

    #[test]
    fn log_or_se_stays_finite_with_multiple_zero_cells() {
        // Two zero cells (a singleton alt allele split across a case and a
        // control, no other carriers) still resolves to a finite, positive SE
        // via the Haldane +0.5 correction: cells become 0.5,0.5,5.5,5.5.
        // 1/0.5 + 1/0.5 + 1/5.5 + 1/5.5 = 2 + 2 + 0.181818*2 = 4.363636;
        // sqrt = 2.088932.
        let se = log_or_se(0, 0, 5, 5).expect("finite via Haldane");
        assert!(se.is_finite() && se > 0.0);
        assert!((se - 2.088932).abs() < 1e-5, "got {se}");
    }

    #[test]
    fn log_or_se_stays_finite_with_three_zero_cells() {
        // Extreme sparsity: only one non-zero cell. Haldane keeps it finite.
        let se = log_or_se(0, 0, 0, 9).expect("finite via Haldane");
        assert!(se.is_finite() && se > 0.0);
    }

    /// Narrowing the result to `f32` must reproduce what the `f32` path
    /// returns, because the GWAS meta path stores `f32` and its output
    /// is compared against existing runs. The old implementation computed the
    /// variance in `f64` and cast once at the end, so this is the same value —
    /// pinned here because the cast now lives at the call site instead.
    #[test]
    fn narrowing_to_f32_reproduces_the_previous_return_type() {
        let se = log_or_se(10, 20, 30, 40).expect("finite") as f32;
        assert!((se - 0.4564354_f32).abs() < 1e-5, "got {se}");
    }
}
