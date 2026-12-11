//! Pair-decision policy: when a pair counts as a conflict, and which of
//! the two variants dies.
//!
//! Pure predicates over `(r², MAF, seq)` — no genotypes, no window, no
//! scan state. Every engine (streaming sweep, two-phase, approximate MIS)
//! routes its decisions through this module, which is what lets them be
//! byte-identical to one another by construction rather than by test.

/// Relative slop applied to both comparisons that can land on an exact
/// boundary: the r² threshold test ([`above_threshold`]) and the
/// keep-higher-MAF tie-break ([`decide_pair`]).
///
/// # Where the value comes from
///
/// `2^-45` — 128 f64 ulps at 1.0, about 2.84e-14. Derived from the error
/// budget of the threshold comparison, which is the only place rounding
/// can actually decide a variant's fate:
///
/// - The threshold arrives as a decimal (`--prune-r2 0.2`) and is stored
///   as the nearest f64, so it already sits up to 1 ulp away from the
///   value the user wrote.
/// - r² is `cov² / (var_x · var_y)`, a chain of roughly ten multiplies,
///   subtractions, and one division over counts that are themselves
///   exact. Each step rounds at most half an ulp, so the result carries
///   on the order of 10 ulps of relative error.
///
/// Together that is ~11 ulps; 128 gives an order of magnitude of
/// headroom, and a power of two keeps the constant exact and the slop a
/// pure exponent shift. This is our own bound over our own kernel — it is
/// not read off any other implementation, and the exact figure is not
/// load-bearing: the engines agree, and the golden kept sets are
/// unchanged, anywhere in this range and at zero.
///
/// # What it buys
///
/// Determinism at the two reachable boundaries, nothing more. An r² that
/// lands on the threshold counts as *below* it, and an equal-MAF pair
/// drops the *later* variant, in both cases regardless of which side
/// rounding fell on.
///
/// It provably never merges two *distinct* MAFs. A MAF is `k / 2n`, so
/// two different ones differ by at least `1 / 2n`, a relative gap of at
/// least `1/n` — wider than this slop for any cohort below `2^45 ≈ 3.5e13`
/// samples. So the MAF arm only ever collapses values that are already
/// equal, and the r² arm only fires on a genuine tie at the threshold.
pub(super) const TIE_EPSILON: f64 = 1.0 / 35_184_372_088_832.0;

const _: () = assert!(TIE_EPSILON == 1.0 / (1u64 << 45) as f64);

/// Whether a pair's r² counts as a conflict: `r2 > threshold * (1 + ε)`.
///
/// Deliberately stricter than `r2 >= threshold` — a pair whose r² lands
/// exactly on the threshold is treated as below it, so a variant is never
/// removed on the strength of a value that rounding could have produced.
#[inline]
pub(super) fn above_threshold(r2: f64, threshold: f64) -> bool {
    r2 > threshold * (1.0 + TIE_EPSILON)
}

/// Which side of a conflicting pair is removed. The pair is always
/// ordered `(scanner, partner)` with `scanner` the earlier seq.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PairOutcome {
    /// The earlier variant is removed: the later one has strictly higher
    /// MAF, past the slop.
    ScannerDies,
    /// The later variant is removed: the earlier one has higher MAF, or
    /// the two are tied within the slop.
    PartnerDies,
}

/// Keep the higher-MAF variant; on a tie, keep the earlier one.
///
/// The later variant survives only when its MAF strictly dominates past
/// [`TIE_EPSILON`], so exact and eps-tied MAFs both remove the later
/// (higher-position, higher-seq) variant. That asymmetry is what makes
/// the outcome independent of which variant the engine happened to reach
/// first.
#[inline]
pub(super) fn decide_pair(scanner_maf: f64, partner_maf: f64) -> PairOutcome {
    if partner_maf > scanner_maf * (1.0 + TIE_EPSILON) {
        PairOutcome::ScannerDies
    } else {
        PairOutcome::PartnerDies
    }
}

/// Total order used by the MIS engines ([`super::approx_mis`]) and the
/// MIS reference ([`super::mis_reference`]): `true` iff `a` outranks `b`.
///
/// Priority is `(MAF descending, seq ascending)` with the same slop
/// [`decide_pair`] applies, so "the highest-priority member of a clique
/// always survives" agrees with the sweep's keep-higher-MAF rule on every
/// pair. Without the shared slop the two could disagree on an eps-tie and
/// the engines would stop being interchangeable.
#[inline]
pub(super) fn priority_higher(a_seq: usize, a_maf: f64, b_seq: usize, b_maf: f64) -> bool {
    if a_maf > b_maf * (1.0 + TIE_EPSILON) {
        true
    } else if b_maf > a_maf * (1.0 + TIE_EPSILON) {
        false
    } else {
        a_seq < b_seq
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn higher_maf_survives_regardless_of_order() {
        assert_eq!(decide_pair(0.2, 0.3), PairOutcome::ScannerDies);
        assert_eq!(decide_pair(0.3, 0.2), PairOutcome::PartnerDies);
    }

    #[test]
    fn exact_maf_tie_removes_the_later_variant() {
        assert_eq!(decide_pair(0.25, 0.25), PairOutcome::PartnerDies);
    }

    #[test]
    fn maf_within_slop_counts_as_a_tie() {
        let m = 0.25_f64;
        // Partner ahead by less than the slop is not "strictly higher",
        // so the later variant still loses.
        assert_eq!(
            decide_pair(m, m * (1.0 + 0.5 * TIE_EPSILON)),
            PairOutcome::PartnerDies
        );
        // Clear of the slop, the later variant's higher MAF wins.
        assert_eq!(
            decide_pair(m, m * (1.0 + 100.0 * TIE_EPSILON)),
            PairOutcome::ScannerDies
        );
    }

    #[test]
    fn threshold_excludes_exact_equality_and_the_slop_band() {
        let t = 0.2_f64;
        assert!(!above_threshold(t, t));
        assert!(!above_threshold(t * (1.0 + 0.5 * TIE_EPSILON), t));
        assert!(above_threshold(t * (1.0 + 100.0 * TIE_EPSILON), t));
        assert!(above_threshold(0.5, t));
    }

    #[test]
    fn priority_breaks_maf_ties_on_earlier_seq() {
        assert!(priority_higher(5, 0.3, 1, 0.2), "higher MAF outranks");
        assert!(!priority_higher(1, 0.2, 5, 0.3));
        assert!(priority_higher(1, 0.25, 5, 0.25), "tie -> earlier seq");
        assert!(!priority_higher(5, 0.25, 1, 0.25));
    }

    #[test]
    fn priority_is_consistent_with_decide_pair() {
        // The two rules must agree on every pair: whoever `decide_pair`
        // keeps is whoever `priority_higher` ranks above.
        for &(a_maf, b_maf) in &[(0.3, 0.2), (0.2, 0.3), (0.25, 0.25)] {
            let scanner_wins = decide_pair(a_maf, b_maf) == PairOutcome::PartnerDies;
            assert_eq!(scanner_wins, priority_higher(0, a_maf, 1, b_maf));
        }
    }
}
