//! Configured Fisher replacement for a triggered SPA or Firth correction.
//!
//! The score path asks once, after that correction's gate is already open.
//! Fisher replaces the solver when the row effective MAC
//! (`BinaryContingencyTable::minor_allele_count`) is at most `--fet-max-mac`
//! and the expected min allele cell is at most `--fet-max-emcc`. Exceeding
//! either ceiling attempts the solver. `0` on either ceiling disables the
//! fallback. One pair of ceilings serves whichever correction runs. Called
//! min cell count is not part of this decision; `--fet-min-cell-count`
//! routes before the score test.

use super::correction_bounds::{emcc_bits, format_emcc_bits, ExpectedMinCell};
use crate::entities::BinaryContingencyTable;

/// Which triggered correction the fallback would replace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CorrectionKind {
    Spa,
    Firth,
}

impl CorrectionKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Spa => "spa",
            Self::Firth => "firth",
        }
    }

    /// Startup-log sentence. [`Self::label`] stays the short token written in
    /// a row's skip detail (`spa skipped: ...`). The two spellings are
    /// different surfaces: the plan uses this sentence, the row log uses the
    /// token.
    pub(crate) const fn display_name(self) -> &'static str {
        match self {
            Self::Spa => "saddle point approximation",
            Self::Firth => "Firth",
        }
    }
}

/// Inclusive ceilings of the sparse-correction Fisher fallback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FisherFallback {
    max_mac: u32,
    max_emcc: f64,
}

impl FisherFallback {
    pub(crate) const fn new(max_mac: u32, max_emcc: f64) -> Self {
        Self { max_mac, max_emcc }
    }

    pub(crate) const fn live_default() -> Self {
        Self::new(
            crate::run::defaults::GWAS_FET_MAX_MAC,
            crate::run::defaults::GWAS_FET_MAX_EMCC,
        )
    }

    #[cfg(test)]
    pub(crate) const fn ceilings(self) -> (u32, f64) {
        (self.max_mac, self.max_emcc)
    }

    #[inline]
    pub(crate) fn is_armed(self) -> bool {
        self.max_mac > 0 && self.max_emcc > 0.0
    }

    /// True when a triggered correction on `table` should emit Fisher
    /// instead. A disabled fallback, or a NaN ceiling, never triggers.
    #[inline]
    pub(crate) fn triggers(self, table: &BinaryContingencyTable) -> bool {
        self.is_armed()
            && table.minor_allele_count() <= self.max_mac
            && ExpectedMinCell::of(table.n, table.n_cases, table.n_alt_alleles)
                .at_most(self.max_emcc)
    }

    /// Startup-log phrase for the correction `kind` runs.
    pub(crate) fn format_phrase(self, kind: CorrectionKind) -> String {
        if !self.is_armed() {
            format!(
                "a sparse row still runs {} (--fet-max-mac or --fet-max-emcc is 0)",
                kind.display_name()
            )
        } else {
            format!(
                "Fisher's exact replaces {} when the minor allele count is at most {} and the expected smallest cell is at most {}",
                kind.display_name(),
                self.max_mac,
                self.max_emcc
            )
        }
    }

    /// Names both ceilings the row met. Call only after [`Self::triggers`].
    pub(crate) fn skip_detail(
        self,
        kind: CorrectionKind,
        table: &BinaryContingencyTable,
    ) -> String {
        let expected = ExpectedMinCell::of(table.n, table.n_cases, table.n_alt_alleles).value();
        format!(
            "{} skipped: effective MAC {} <= --fet-max-mac {}; expected min cell count {} <= --fet-max-emcc {}",
            kind.label(),
            table.minor_allele_count(),
            self.max_mac,
            format_emcc_bits(emcc_bits(expected)),
            self.max_emcc
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{CorrectionKind, FisherFallback};
    use crate::entities::BinaryContingencyTable;

    /// `n` genotyped samples, `cases` of them cases, `minor` minor alleles all
    /// carried by controls. Expected min cell is `min(cases, controls) *
    /// minor / n`.
    fn table(n: u32, cases: u32, minor: u32) -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: 0,
            n_ref_cases: 2 * cases,
            n_alt_controls: minor,
            n_ref_controls: 2 * (n - cases) - minor,
            n,
            n_cases: cases,
            n_controls: n - cases,
            n_alt_alleles: minor,
            n_ref_alleles: 2 * n - minor,
            min_cell_count: 0,
            n_gt_missing: 0,
        }
    }

    #[test]
    fn both_ceilings_are_inclusive() {
        let fallback = FisherFallback::live_default();
        // MAC 100, EMCC 30 * 100 / 1000 = 3 exactly: on both ceilings.
        assert!(fallback.triggers(&table(1000, 30, 100)));
        // MAC 101 exceeds the MAC ceiling.
        assert!(!fallback.triggers(&table(1000, 5, 101)));
        // EMCC 31 * 100 / 1000 = 3.1 exceeds the EMCC ceiling.
        assert!(!fallback.triggers(&table(1000, 31, 100)));
        // MAC 100 with EMCC 0.5: the old strict rule attempted the solver.
        assert!(fallback.triggers(&table(1000, 5, 100)));
    }

    #[test]
    fn zero_on_either_ceiling_disables_the_fallback() {
        let sparse = table(1000, 5, 1);
        assert!(!FisherFallback::new(0, 3.0).triggers(&sparse));
        assert!(!FisherFallback::new(100, 0.0).triggers(&sparse));
        assert!(!FisherFallback::new(100, f64::NAN).triggers(&sparse));
    }

    #[test]
    fn a_fractional_emcc_ceiling_compares_exactly() {
        // EMCC 25 * 10 / 100 = 2.5.
        assert!(FisherFallback::new(100, 2.5).triggers(&table(100, 25, 10)));
        assert!(!FisherFallback::new(100, 2.49).triggers(&table(100, 25, 10)));
    }

    #[test]
    fn format_phrase_names_the_correction_and_both_inclusive_ceilings() {
        let live = FisherFallback::live_default();
        assert_eq!(
            live.format_phrase(CorrectionKind::Firth),
            "Fisher's exact replaces Firth when the minor allele count is at most 100 and the expected smallest cell is at most 3"
        );
        assert_eq!(
            live.format_phrase(CorrectionKind::Spa),
            "Fisher's exact replaces saddle point approximation when the minor allele count is at most 100 and the expected smallest cell is at most 3"
        );
        assert_eq!(
            FisherFallback::new(0, 3.0).format_phrase(CorrectionKind::Firth),
            "a sparse row still runs Firth (--fet-max-mac or --fet-max-emcc is 0)"
        );
    }

    #[test]
    fn skip_detail_names_the_correction_the_counts_and_the_flags() {
        assert_eq!(
            FisherFallback::live_default().skip_detail(CorrectionKind::Spa, &table(1000, 30, 40)),
            "spa skipped: effective MAC 40 <= --fet-max-mac 100; expected min cell count 1.200000 <= --fet-max-emcc 3"
        );
    }
}
