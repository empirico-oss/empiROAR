//! Which planned sites the synthetic reference writes alt-major, and what base
//! each position ends up carrying.
//!
//! Pure decision logic: no I/O, no tskit, and no knowledge of FASTA line lengths.
//! [`super::fasta`] consumes it, and so can a test that wants the bases without a
//! file.

use serde::{Deserialize, Serialize};

use empiroar_trees::plan::chrom_plan::{ChromPlan, PlannedRow, PlannedRows};
use empiroar_trees::plan::policy::{is_nucleotide_state, splitmix64_finalize, StableHasher};
use empiroar_trees::plan::PlanPolicy;
use empiroar_trees::reference_report::ReferenceTally;
use empiroar_trees::TreesError;

use crate::error::{Result, SimulationError};

/// Version tag folded into the alt-major draw.
///
/// Bumping this re-rolls which sites are alt-major for every seed. It is separate
/// from [`empiroar_trees::reference_report::REFERENCE_REPORT_VERSION`] because the
/// two change for
/// different reasons: one is the report's shape, this one is the draw's meaning.
const ALT_MAJOR_DRAW_VERSION: u64 = 1;

/// The per-row alt-major decision, primed with everything that is constant across a
/// chromosome.
///
/// # Why this is not an RNG
///
/// The obvious implementation is one seeded generator per chromosome, drawing once
/// per row. It is also the one bug this type exists to prevent: a generator's `n`th
/// output depends on how many times it has been drawn, so any change in the order
/// or the granularity of the walk — a resumed run, a chromosome planned on its own
/// rather than with its siblings, a future parallel reference pass — moves the
/// entire selection. The FASTA would still look plausible and pass two would still
/// align against it, so nothing would fail; the run would simply not be the run its
/// seed names. Here each row's draw is a hash of `(version, seed, chrom, row index)`
/// and depends on nothing else, so it is reproducible from the seed alone and in any
/// order.
///
/// [`StableHasher`] is `Copy`, which is what makes the constant prefix a one-time
/// cost: `selects` copies the primed state rather than re-hashing the chromosome
/// name tens of millions of times.
#[derive(Debug, Clone, Copy)]
pub struct AltMajorDraw {
    primed: StableHasher,
    /// `alt_major_fraction` scaled onto the 64-bit key space, as a `u128` so the
    /// `1.0` case is representable rather than a special case.
    threshold: u128,
}

impl AltMajorDraw {
    /// Prime the draw for one chromosome.
    pub fn new(policy: &PlanPolicy, chrom: &str) -> Self {
        let mut primed = StableHasher::new();
        primed
            .write_u64(ALT_MAJOR_DRAW_VERSION)
            .write_u64(policy.alt_major_seed)
            .write_field(chrom.as_bytes());
        Self {
            primed,
            threshold: threshold_of(policy.alt_major_fraction),
        }
    }

    /// Whether the row at `row_index` should have its ALT written as the reference.
    ///
    /// The row index is the plan's own ordinal, so the answer is the same whether
    /// the row is reached by a full walk or by a random-access window.
    ///
    /// FNV-1a alone would not do here — see [`splitmix64_finalize`] for what the
    /// mixing round is for.
    pub fn selects(&self, row_index: usize) -> bool {
        let mut hasher = self.primed;
        hasher.write_u64(row_index as u64);
        u128::from(splitmix64_finalize(hasher.finish())) < self.threshold
    }
}

/// `fraction` as a count of the `2^64` keys it should accept.
///
/// Computed against `2^64` in `u128` rather than against `u64::MAX` so that `1.0`
/// accepts every key and `0.0` accepts none without either being special-cased. A
/// non-finite fraction accepts none: [`PlanPolicy::validate`] rejects one before a
/// plan is ever built, and this is the answer that fails safe if it is somehow
/// reached.
fn threshold_of(fraction: f64) -> u128 {
    if !fraction.is_finite() || fraction <= 0.0 {
        return 0;
    }
    if fraction >= 1.0 {
        return 1u128 << 64;
    }
    // The f64 -> u128 cast saturates rather than wrapping, and the bounds above put
    // the product inside `0..2^64` regardless.
    (fraction * 18_446_744_073_709_551_616.0) as u128
}

/// Why a position carries the base it does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BaseOrigin {
    /// The site's ancestral allele. The ordinary case: the row is ref-major and the
    /// aligner will report it unswapped.
    Reference,
    /// A derived allele the draw selected, making this site alt-major.
    AlternateAllele,
    /// The draw selected only rows whose ALT is wider than one base, so the
    /// ancestral allele was written after all.
    ///
    /// Distinguished from [`BaseOrigin::Reference`] because it is the difference
    /// between "this site was not drawn" and "this site was drawn and could not be
    /// honoured", and only the second explains a realised alt-major rate below the
    /// requested fraction.
    ReferenceWideAlternate,
}

/// One planned position and the base the FASTA carries there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedBase {
    /// 1-based base pair.
    pub pos: u32,
    /// The byte written at `pos`, always one of `ACGT`.
    pub base: u8,
    pub origin: BaseOrigin,
}

impl PlannedBase {
    /// Whether this position was written alt-major.
    pub fn is_alt_major(&self) -> bool {
        matches!(self.origin, BaseOrigin::AlternateAllele)
    }
}

/// Count `base` into `tally`.
///
/// A free function rather than a method on [`ReferenceTally`], which is
/// [`empiroar_trees`]'s: it is a serde payload field on `ReferenceContig` and the
/// report that carries it is read back on the other side of the crate boundary, so
/// nothing here can hang an inherent method over [`PlannedBase`] off it.
fn observe(tally: &mut ReferenceTally, base: &PlannedBase) {
    tally.positions += 1;
    if base.is_alt_major() {
        tally.alt_major_positions += 1;
    }
}

/// Walks a plan's rows and yields one [`PlannedBase`] per distinct position.
///
/// Fallible per item rather than up front. A plan whose REF differs between two
/// rows at the same base pair, or whose positions do not ascend, has no single base
/// to write, and picking one anyway would produce a reference that silently
/// disagrees with the plan on those rows — the one failure this whole workflow is
/// built to make impossible.
pub struct PlannedBases<'a> {
    rows: PlannedRows<'a>,
    /// The first row of the next position, read one row past the current group.
    pending: Option<PlannedRow<'a>>,
    previous_pos: Option<u32>,
    draw: AltMajorDraw,
    tally: ReferenceTally,
}

impl<'a> PlannedBases<'a> {
    /// Walk `plan`'s rows in order.
    pub fn new(plan: &'a ChromPlan) -> Self {
        Self {
            rows: plan.rows(),
            pending: None,
            previous_pos: None,
            draw: AltMajorDraw::new(plan.policy(), plan.chrom()),
            tally: ReferenceTally::default(),
        }
    }

    /// The counts accumulated so far. Complete once the walk has ended.
    pub fn tally(&self) -> ReferenceTally {
        self.tally
    }
}

impl Iterator for PlannedBases<'_> {
    type Item = Result<PlannedBase>;

    fn next(&mut self) -> Option<Self::Item> {
        let first = self.pending.take().or_else(|| self.rows.next())?;
        let pos = first.pos;
        if let Some(previous) = self.previous_pos {
            if pos <= previous {
                return Some(Err(position_error(
                    pos,
                    format!(
                        "planned positions must ascend, but bp {pos} follows bp {previous}; \
                         the reference writes one base per position and cannot revisit one"
                    ),
                )));
            }
        }
        self.previous_pos = Some(pos);

        let ref_allele = first.ref_allele();
        let mut narrow_alt: Option<&str> = None;
        let mut wide_alt_declined = false;
        let mut row = Some(first);
        while let Some(current) = row {
            if current.pos != pos {
                self.pending = Some(current);
                break;
            }
            if current.ref_allele() != ref_allele {
                return Some(Err(position_error(
                    pos,
                    format!(
                        "rows at bp {pos} disagree about REF ({ref_allele} and {}); \
                         the position mapper gives each site its own base pair, so this \
                         plan is not one the reference can describe",
                        current.ref_allele()
                    ),
                )));
            }
            if self.draw.selects(current.index) {
                self.tally.selected += 1;
                if !current.alt_is_single_base() {
                    self.tally.declined_wide_alt += 1;
                    wide_alt_declined = true;
                } else if narrow_alt.is_none() {
                    narrow_alt = Some(current.alt_allele());
                } else {
                    self.tally.declined_shared_position += 1;
                }
            }
            row = self.rows.next();
        }

        let base = match base_for(pos, ref_allele, narrow_alt, wide_alt_declined) {
            Ok(base) => base,
            Err(e) => return Some(Err(e)),
        };
        observe(&mut self.tally, &base);
        Some(Ok(base))
    }
}

/// The base one position carries, and why.
///
/// `narrow_alt` is the ALT of the row the draw selected, `wide_alt_declined` says
/// whether it selected only rows too wide to write. Split out as a free function
/// because it is the whole of the alt-major policy and deserves to be tested
/// without a plan behind it.
fn base_for(
    pos: u32,
    ref_allele: &str,
    narrow_alt: Option<&str>,
    wide_alt_declined: bool,
) -> Result<PlannedBase> {
    let ref_base = sole_base(ref_allele).ok_or_else(|| {
        position_error(
            pos,
            format!(
                "REF {ref_allele} is not a single nucleotide, so the synthetic reference \
                 has no base to write for it"
            ),
        )
    })?;
    let (base, origin) = match narrow_alt.and_then(sole_base) {
        Some(alt_base) => (alt_base, BaseOrigin::AlternateAllele),
        None if wide_alt_declined => (ref_base, BaseOrigin::ReferenceWideAlternate),
        None => (ref_base, BaseOrigin::Reference),
    };
    Ok(PlannedBase { pos, base, origin })
}

/// A label's single byte, or `None` when it is not one nucleotide.
///
/// Delegates the test to [`is_nucleotide_state`] rather than checking the length
/// here: the FASTA reader rejects any byte outside `ACGTN`, so "one byte long" is
/// not the condition that matters — "one byte the reader will accept" is, and the
/// planner already owns that predicate.
fn sole_base(label: &str) -> Option<u8> {
    let bytes = label.as_bytes();
    if is_nucleotide_state(bytes) {
        Some(bytes[0])
    } else {
        None
    }
}

/// Position failures reuse [`TreesError::Alleles`], the only site-scoped variant in
/// either crate, whose message reads `site at position {p}: {detail}`. The `p` here
/// is the base pair rather than the tree-sequence coordinate, which the reference
/// pass does not have, so every message says `bp` explicitly.
fn position_error(pos: u32, detail: impl Into<String>) -> SimulationError {
    SimulationError::Trees(TreesError::Alleles {
        site_position: f64::from(pos),
        detail: detail.into(),
    })
}

static_assert_send_sync!(AltMajorDraw);

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::fixtures;
    use crate::reference::test_support::{plans_of, policy};
    use empiroar_trees::plan::chroms::ChromSpec;

    use super::*;

    #[test]
    fn the_same_seed_selects_the_same_rows_twice_and_a_different_seed_does_not() {
        let selected = |seed: u64| -> BTreeSet<usize> {
            let draw = AltMajorDraw::new(&policy(0.3, seed), "chr1");
            (0..2_000).filter(|index| draw.selects(*index)).collect()
        };
        let first = selected(42);
        assert_eq!(
            first,
            selected(42),
            "the draw must be a function of the seed"
        );
        assert_ne!(first, selected(43));
        // The chromosome is in the key too, so two chromosomes of one run do not
        // share a selection pattern.
        let other_chrom = AltMajorDraw::new(&policy(0.3, 42), "chr2");
        let elsewhere: BTreeSet<usize> = (0..2_000)
            .filter(|index| other_chrom.selects(*index))
            .collect();
        assert_ne!(first, elsewhere);
    }

    /// The rows a seed selects are part of the on-disk contract: pass two aligns
    /// against the bases pass one drew, and a mixer swapped for a lookalike would
    /// move the whole selection while every property test above still passed.
    #[test]
    fn the_selection_for_a_known_seed_is_pinned() {
        let draw = AltMajorDraw::new(&policy(0.5, 20_260_831), "chr1");
        let selected: Vec<usize> = (0..12).filter(|index| draw.selects(*index)).collect();
        assert_eq!(selected, vec![0, 2, 5, 6]);
    }

    /// One chromosome's selection must not depend on whether its siblings were
    /// planned in the same pass: `chr1`'s rows are the same rows either way.
    #[test]
    fn planning_a_chromosome_alone_selects_the_same_rows_as_planning_it_with_siblings() {
        let policy = policy(0.5, 9);
        let handle = fixtures::three_tree_diploid_cohort();
        let together = plans_of(&handle, "chr1:0-160,chr2:160-300", &policy);
        let spec = ChromSpec::parse("chr1:0-160,chr2:160-300").expect("spec");
        let alone = ChromPlan::build(&handle, &spec, "chr1", &policy).expect("chr1 alone");

        let bases_of = |plan: &ChromPlan| -> Vec<PlannedBase> {
            PlannedBases::new(plan)
                .collect::<Result<Vec<_>>>()
                .expect("bases")
        };
        assert_eq!(bases_of(&together[0]), bases_of(&alone));
    }

    /// The draw's realised rate is the requested fraction. FNV-1a is stable but not
    /// an avalanche function, so this measures the mixing the module claims rather
    /// than asserting it in a comment.
    #[test]
    fn the_realised_alt_major_rate_matches_the_requested_fraction() {
        const ROWS: usize = 200_000;
        for (fraction, low, high) in [(0.01, 1_800, 2_200), (0.5, 99_000, 101_000)] {
            let draw = AltMajorDraw::new(&policy(fraction, 20_260_831), "chr1");
            let selected = (0..ROWS).filter(|index| draw.selects(*index)).count();
            assert!(
                (low..=high).contains(&selected),
                "fraction {fraction}: {selected} of {ROWS} selected, expected {low}..={high}"
            );
        }
        let all = AltMajorDraw::new(&policy(1.0, 1), "chr1");
        let none = AltMajorDraw::new(&policy(0.0, 1), "chr1");
        assert!((0..1_000).all(|index| all.selects(index)));
        assert!(!(0..1_000).any(|index| none.selects(index)));
    }

    /// A two-character ALT — the fifth and later states of a relabelled site — cannot
    /// be one base, so the position stays ref-major and the draw is recorded as
    /// declined rather than as never having happened.
    #[test]
    fn a_selected_row_whose_alt_is_wider_than_one_base_stays_ref_major() {
        let honoured = base_for(20, "A", Some("T"), false).expect("narrow alt");
        assert_eq!(
            honoured,
            PlannedBase {
                pos: 20,
                base: b'T',
                origin: BaseOrigin::AlternateAllele
            }
        );
        let declined = base_for(20, "A", None, true).expect("wide alt");
        assert_eq!(
            declined,
            PlannedBase {
                pos: 20,
                base: b'A',
                origin: BaseOrigin::ReferenceWideAlternate
            }
        );
        assert!(!declined.is_alt_major());
        // Distinct from a position the draw never selected, which is the difference
        // between a rate below target and a rate on target.
        let undrawn = base_for(20, "A", None, false).expect("no draw");
        assert_eq!(undrawn.origin, BaseOrigin::Reference);
        // A two-character label offered as the winning ALT is refused by the same
        // predicate, so a caller cannot route one past the check.
        assert_eq!(
            base_for(20, "A", Some("AT"), false)
                .expect("wide winner")
                .origin,
            BaseOrigin::Reference
        );
    }

    #[test]
    fn a_ref_allele_that_is_not_one_nucleotide_is_an_error_not_an_n() {
        // Unreachable from either labelling policy — index 0 of the relabelling
        // vocabulary is always a single base — but writing `N` for it would produce a
        // reference that disagrees with the plan at that row and reports nothing.
        let err = base_for(20, "AT", None, false).expect_err("wide REF");
        assert!(
            matches!(err, SimulationError::Trees(TreesError::Alleles { .. })),
            "unexpected error: {err}"
        );
        assert!(err.to_string().contains("single nucleotide"));
        assert!(base_for(20, "0", None, false).is_err());
    }
}
