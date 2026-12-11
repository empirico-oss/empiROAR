//! f64 site position to u32 bp, with a deterministic collision policy.
//!
//! A tree sequence's coordinate space is continuous: `site.position` is an `f64`
//! over `[0, sequence_length)`. ROAR, VCF and every downstream consumer index
//! variants by an integer base pair, and the ROAR schema stores it as a `u32`. So
//! a projection is unavoidable, and at the target scale it is not injective:
//! tens of millions of sites over a coordinate space of comparable size means
//! many sites round to the same integer. Collisions are the normal case here, not
//! an edge case.
//!
//! Both passes of the reference workflow must land every site on the same bp —
//! the FASTA base written for a site is only the right REF if the ingest pass
//! agrees where that site is. The bump rule below is order-dependent, which is
//! precisely why it lives behind one stateful type that both passes drive over
//! the same site sequence, rather than as a helper each pass calls its own way.

use serde::{Deserialize, Serialize};

use crate::error::{Result, TreesError};

/// The smallest base pair a row may carry.
///
/// ROAR and VCF positions are 1-based, so a site at coordinate `0.4` must not
/// become bp `0`: a `pos = 0` row is not addressable by any consumer, and the
/// synthetic reference has no base to write for it.
pub const MIN_BP: u32 = 1;

/// Position failures have no variant of their own in [`TreesError`].
///
/// [`TreesError::Alleles`] is the crate's only site-scoped variant and
/// renders as `site at position {p}: {detail}`, which is exactly the message
/// wanted here. A dedicated `Position` variant would read better, but `error.rs`
/// belongs to another unit; keeping the choice in this one function means adding
/// that variant later is a single-line change.
fn position_error(position: f64, detail: impl Into<String>) -> TreesError {
    TreesError::Alleles {
        site_position: position,
        detail: detail.into(),
    }
}

/// The stateless half of the mapping: `round(position)`, clamped up to [`MIN_BP`].
///
/// `f64::round` breaks ties away from zero, which for the non-negative positions a
/// tree sequence produces means `x.5` rounds up. That is arbitrary but fixed, and
/// fixed is the whole requirement.
pub fn round_to_bp(position: f64) -> Result<u32> {
    if !position.is_finite() {
        return Err(position_error(
            position,
            "site position is not a finite coordinate, so it has no base pair",
        ));
    }
    if position < 0.0 {
        return Err(position_error(
            position,
            "site position is negative, which no coordinate space this crate reads permits",
        ));
    }
    let rounded = position.round();
    if rounded > f64::from(u32::MAX) {
        return Err(position_error(
            position,
            format!(
                "site position rounds to {rounded}, past the u32 base-pair ceiling {}; \
                 ROAR stores positions as u32, so this coordinate space cannot be ingested",
                u32::MAX
            ),
        ));
    }
    // The bounds above make the cast exact: `rounded` is a non-negative integral
    // f64 no greater than u32::MAX.
    Ok((rounded as u32).max(MIN_BP))
}

/// How far the emitted base pairs departed from `round(position)`.
///
/// Reported rather than hidden: a plan whose sites were nudged is still a valid
/// plan, but the amount of nudging is the difference between "a handful of ties
/// broken" and "the coordinate space is too small for this many sites and every
/// position downstream of the first collision is fiction". A caller that cares can
/// look; the fingerprint folds these in either way, so the two passes cannot
/// disagree about how much bumping happened.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PositionIrregularity {
    /// Sites whose emitted bp had to be moved past what [`round_to_bp`] gave
    /// them. The 1-based clamp is part of that mapping, so a site at coordinate
    /// `0.4` is not itself counted as bumped — only a later site it then collides
    /// with is.
    pub bumped_sites: u64,
    /// The largest distance any site was moved, in bp.
    pub max_bump_bp: u32,
}

impl PositionIrregularity {
    /// True when every site landed on its own rounded position.
    pub fn is_clean(&self) -> bool {
        self.bumped_sites == 0
    }
}

/// Maps site positions to strictly increasing base pairs, in emission order.
///
/// Stateful by design: the bp a site gets depends on what was emitted before it.
/// One mapper corresponds to one chromosome's site sequence, driven from the
/// first site to the last.
#[derive(Debug, Clone, Default)]
pub struct PositionMapper {
    previous: Option<u32>,
    irregularity: PositionIrregularity,
}

impl PositionMapper {
    pub fn new() -> Self {
        Self::default()
    }

    /// The base pair for the next site in order.
    ///
    /// The policy: `round(position)`, and if that is not strictly greater than the
    /// previously emitted bp, emit `previous + 1` instead. The result is strictly
    /// increasing, which is what the ROAR row ordering and the reference FASTA
    /// layout both require.
    ///
    /// Non-decreasing input is not enforced. A site that arrives out of order is
    /// bumped like any other collision — it cannot be silently dropped or
    /// reordered — and shows up as a large [`PositionIrregularity::max_bump_bp`],
    /// which is the honest report of what happened. Enforcing sorted input here
    /// would duplicate a guarantee the site table already gives and would give the
    /// two passes a second way to disagree.
    pub fn next_bp(&mut self, position: f64) -> Result<u32> {
        let natural = round_to_bp(position)?;
        let Some(previous) = self.previous else {
            self.previous = Some(natural);
            return Ok(natural);
        };
        if natural > previous {
            self.previous = Some(natural);
            return Ok(natural);
        }
        // A bump chain that reaches the ceiling is an error rather than a wrap: a
        // wrapped position is a row that sorts before everything and aligns
        // against the wrong reference base, and it would be indistinguishable from
        // a genuine site once written.
        let bumped = previous.checked_add(1).ok_or_else(|| {
            position_error(
                position,
                format!(
                    "collision bump from bp {previous} would exceed the u32 base-pair ceiling; \
                     the coordinate space cannot hold this many sites"
                ),
            )
        })?;
        self.irregularity.bumped_sites += 1;
        self.irregularity.max_bump_bp = self.irregularity.max_bump_bp.max(bumped - natural);
        self.previous = Some(bumped);
        Ok(bumped)
    }

    /// The last bp emitted, or `None` before the first site.
    pub fn last_bp(&self) -> Option<u32> {
        self.previous
    }

    /// The bump counters accumulated so far.
    pub fn irregularity(&self) -> PositionIrregularity {
        self.irregularity
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic generator, so the property loop below is reproducible
    /// without pulling an RNG into a module that otherwise has no dependencies.
    /// The constants are Numerical Recipes' LCG.
    struct Lcg(u32);

    impl Lcg {
        fn next_f64(&mut self, scale: f64) -> f64 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(self.0) / f64::from(u32::MAX) * scale
        }
    }

    #[test]
    fn a_run_of_identical_positions_becomes_consecutive_base_pairs() {
        let mut m = PositionMapper::new();
        let got: Vec<u32> = (0..4)
            .map(|_| m.next_bp(500.2).expect("mappable"))
            .collect();
        assert_eq!(got, vec![500, 501, 502, 503]);
        assert_eq!(
            m.irregularity(),
            PositionIrregularity {
                bumped_sites: 3,
                max_bump_bp: 3
            }
        );
    }

    /// The obvious wrong implementation keeps a running offset, or bumps relative
    /// to the rounded position rather than the previous emission, and so drags a
    /// naturally-larger site backwards or forwards. Both are caught here.
    #[test]
    fn a_naturally_larger_position_after_a_bump_keeps_its_own_base_pair() {
        let mut m = PositionMapper::new();
        assert_eq!(m.next_bp(10.0).unwrap(), 10);
        assert_eq!(m.next_bp(10.4).unwrap(), 11, "collision bumps to 11");
        assert_eq!(m.next_bp(10.6).unwrap(), 12, "11 is taken, so 12");
        assert_eq!(
            m.next_bp(60.0).unwrap(),
            60,
            "a site far past the bump chain is untouched, not offset by it"
        );
        assert_eq!(m.next_bp(60.1).unwrap(), 61);
        assert_eq!(
            m.irregularity(),
            PositionIrregularity {
                bumped_sites: 3,
                max_bump_bp: 1
            },
            "three ties broken, none by more than one bp"
        );
    }

    #[test]
    fn positions_below_one_are_clamped_and_still_strictly_increase() {
        let mut m = PositionMapper::new();
        assert_eq!(m.next_bp(0.0).unwrap(), MIN_BP, "bp 0 is not addressable");
        assert_eq!(m.next_bp(0.4).unwrap(), 2);
        assert_eq!(m.next_bp(1.2).unwrap(), 3);
        assert_eq!(m.irregularity().bumped_sites, 2);
    }

    #[test]
    fn an_out_of_order_site_is_bumped_and_the_bump_distance_reports_it() {
        let mut m = PositionMapper::new();
        assert_eq!(m.next_bp(1_000.0).unwrap(), 1_000);
        assert_eq!(
            m.next_bp(10.0).unwrap(),
            1_001,
            "an out-of-order site is bumped, never emitted behind its predecessor"
        );
        assert_eq!(m.irregularity().max_bump_bp, 991);
    }

    #[test]
    fn strict_monotonicity_holds_over_a_few_hundred_generated_positions() {
        // A coordinate space deliberately smaller than the number of sites, so
        // collisions are dense rather than incidental.
        let mut gen = Lcg(0xC0FF_EE01);
        let mut positions: Vec<f64> = (0..400).map(|_| gen.next_f64(250.0)).collect();
        positions.sort_by(|a, b| a.partial_cmp(b).expect("generated values are finite"));

        let mut m = PositionMapper::new();
        let mut previous: Option<u32> = None;
        let mut bumped = 0u64;
        for &p in &positions {
            let bp = m.next_bp(p).expect("mappable");
            let natural = round_to_bp(p).unwrap();
            assert!(
                bp >= natural,
                "a site is never moved below its own position"
            );
            if bp > natural {
                bumped += 1;
            }
            if let Some(prev) = previous {
                assert!(bp > prev, "{bp} must be strictly greater than {prev}");
            }
            previous = Some(bp);
        }
        assert!(
            bumped > 0,
            "the generated spacing must actually exercise collisions"
        );
        assert_eq!(
            m.irregularity().bumped_sites,
            bumped,
            "the counter must match what the emitted values show"
        );
    }

    #[test]
    fn the_same_positions_in_the_same_order_always_map_identically() {
        let positions = [7.5, 7.5, 7.6, 40.0, 40.4, 40.5];
        let run = |()| {
            let mut m = PositionMapper::new();
            let bps: Vec<u32> = positions.iter().map(|p| m.next_bp(*p).unwrap()).collect();
            (bps, m.irregularity())
        };
        assert_eq!(run(()), run(()));
    }

    #[test]
    fn a_bump_chain_that_would_pass_the_u32_ceiling_is_an_error() {
        let mut m = PositionMapper::new();
        let top = f64::from(u32::MAX);
        assert_eq!(m.next_bp(top).unwrap(), u32::MAX);
        let err = m.next_bp(top).expect_err("no bp is left to bump into");
        assert!(matches!(err, TreesError::Alleles { .. }));
        assert!(err.to_string().contains("ceiling"), "{err}");
    }

    #[test]
    fn positions_outside_the_representable_range_are_rejected_not_saturated() {
        assert!(round_to_bp(f64::NAN).is_err());
        assert!(round_to_bp(f64::INFINITY).is_err());
        assert!(round_to_bp(-1.0).is_err());
        assert!(
            round_to_bp(f64::from(u32::MAX) + 1_000.0).is_err(),
            "saturating here would silently pile sites onto the last bp"
        );
    }

    /// The two accessors the rest of the crate reads this mapper through.
    ///
    /// Neither had a test. `irregularity()`'s *fields* are pinned by the tests
    /// above, but `is_clean` -- the predicate the plan roll-up and the CLI's
    /// irregularity report both branch on -- was only ever asserted through those
    /// fields, so it could return `true` unconditionally and nothing in the crate
    /// would fail. `last_bp` was read by nothing at all, and could return `None`,
    /// `Some(0)` or `Some(1)` undetected. All four are cargo-mutants survivors.
    #[test]
    fn the_mappers_accessors_report_what_it_actually_did() {
        let mut m = PositionMapper::new();
        assert_eq!(m.last_bp(), None, "nothing emitted yet");
        assert!(m.irregularity().is_clean(), "and so nothing bumped yet");

        assert_eq!(m.next_bp(500.2).expect("mappable"), 500);
        assert_eq!(m.last_bp(), Some(500), "the bp just emitted");
        assert!(
            m.irregularity().is_clean(),
            "a site landing on its own rounded bp is not a bump"
        );

        // A second site rounding onto an occupied bp is moved past it, which is
        // the one thing `is_clean` is meant to report.
        assert_eq!(m.next_bp(500.2).expect("mappable"), 501);
        assert_eq!(m.last_bp(), Some(501), "the bumped bp, not the rounded one");
        assert!(!m.irregularity().is_clean(), "one site had to be moved");
        assert_eq!(
            m.irregularity().bumped_sites,
            1,
            "and is_clean agrees with it"
        );
    }
}
