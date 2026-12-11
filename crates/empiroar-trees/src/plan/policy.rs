//! Policy values that decide a plan, and the fingerprint over them.
//!
//! A plan is a pure function of a tree sequence's tables and the values here. The
//! reference pass serialises this policy into its JSON report and the ingest pass
//! reads it back, so the two passes are driven by one set of numbers rather than
//! by two call sites that happen to pass the same arguments.
//!
//! The fingerprint closes the remaining gap. Equal policies do not prove equal
//! plans — the tree sequence could have been regenerated between passes — so the
//! reference pass also records a hash over what it actually planned, and the
//! ingest pass recomputes it. A mismatch means the FASTA base at a bp is not the
//! REF of the row that will be written there, which is silent data corruption; it
//! is [`TreesError::PlanFingerprintMismatch`], never a warning.
//!
//! Every hash primitive the crate uses lives here for the same reason: the
//! reference draw, the missingness key and the fingerprint all have to be the same
//! function on two different runs, and a mixer that exists in two places is a mixer
//! that can drift. The symptom of drift is not a compile error — it is a
//! fingerprint mismatch between two passes that agree perfectly, or a site
//! selection that quietly moved.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{Result, TreesError};
use crate::plan::positions::PositionIrregularity;

/// The issue's "~1% alt-major" target: the fraction of sites the synthetic
/// reference deliberately writes with the ALT base, so the alignment path
/// produces genuinely `Swapped` rows instead of being exercised only in theory.
pub const DEFAULT_ALT_MAJOR_FRACTION: f64 = 0.01;

/// The default seed for the alt-major draw.
///
/// Fixed rather than drawn from the clock: an unseeded run must still be
/// reproducible, because "regenerate the reference and re-ingest" has to produce
/// the same dataset twice. The particular value carries no meaning.
pub const DEFAULT_ALT_MAJOR_SEED: u64 = 0x5A17_4D41_4A4F_5200;

/// How many distinct allele states one site may carry.
///
/// The label vocabulary is single nucleotides followed by two-nucleotide words
/// (see [`nucleotide_label`]), which is 20 labels. The cap is not a limitation so
/// much as a tripwire: a site with twenty alleles does not come out of an msprime
/// mutation model, it comes out of a misconfigured one, and inventing ever-longer
/// labels would bury that in a dataset instead of reporting it.
pub const MAX_LABELLED_STATES: usize = 20;

/// What to do with allele states that are not nucleotides.
///
/// Plenty of mutation models do not produce nucleotides. A binary model — the
/// legacy `msprime.mutate`'s default, and `msprime.BinaryMutationModel` when
/// named explicitly — gives every site the states `"0"` and `"1"`;
/// `msprime.InfiniteAlleles` gives integer strings. A reference FASTA has no base
/// to write for `"0"`, so such a state has to be mapped to a nucleotide before a
/// row can be labelled at all. (`msprime.sim_mutations` itself defaults to
/// `JC69`, which does produce nucleotides.)
///
/// [`AlleleLabelling::RequireNucleotide`] is the default, and the asymmetry is
/// deliberate. Relabelling invents REF and ALT: the labels it produces are
/// positional (`A`, `C`, `G`, `T` in derived-state byte order) rather than
/// biological, and nothing downstream can tell them from real ones — a cohort
/// relabelled by default would come out looking nucleotide-clean while every REF
/// and ALT in it was arbitrary, which is fatal for anyone comparing it to real
/// data and invisible to every check. So the relabel arm exists for a caller who
/// *knows* they ran a non-nucleotide model and wants deterministic labels anyway,
/// and it has to be asked for by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum AlleleLabelling {
    /// Reject a site whose states are not all single nucleotides. The default:
    /// a run that cannot label a site honestly says so instead of guessing.
    #[default]
    RequireNucleotide,
    /// Pass a site through untouched when every one of its states is already a
    /// single nucleotide; otherwise relabel all of them deterministically. The
    /// decision is per *site*, never per state: relabelling only the non-nucleotide
    /// states of a mixed site could map two distinct states onto the same letter.
    RelabelNonNucleotide,
}

impl AlleleLabelling {
    /// The one spelling of each variant: the serde rename, the `FromStr` input,
    /// the [`fmt::Display`] output, and the fingerprint's tag.
    ///
    /// A string rather than the variant's ordinal, so adding or reordering
    /// variants cannot change the fingerprint of a policy that did not change.
    /// One function rather than a separate fingerprint tag, because the spelling
    /// is already the report's wire format — a rename breaks deserialising an old
    /// report before its fingerprint is ever compared, so a second copy insulates
    /// nothing and only gives the two a way to drift.
    const fn as_str(self) -> &'static str {
        match self {
            Self::RequireNucleotide => "require-nucleotide",
            Self::RelabelNonNucleotide => "relabel-non-nucleotide",
        }
    }
}

impl fmt::Display for AlleleLabelling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Accepts exactly what serde writes, so a value copied out of a reference
/// report is a usable flag value. Follows [`crate::plan::chroms::ChromSpec`]:
/// the spelling lives once, beside the type, rather than in a match inside
/// whichever crate happens to be parsing a command line.
impl FromStr for AlleleLabelling {
    type Err = TreesError;

    fn from_str(s: &str) -> Result<Self> {
        const ACCEPTED: [AlleleLabelling; 2] = [
            AlleleLabelling::RequireNucleotide,
            AlleleLabelling::RelabelNonNucleotide,
        ];
        ACCEPTED
            .into_iter()
            .find(|labelling| labelling.as_str() == s.trim())
            .ok_or_else(|| TreesError::Config {
                detail: format!(
                    "unknown allele labelling '{s}'; the accepted values are {}",
                    ACCEPTED
                        .iter()
                        .map(|labelling| format!("'{labelling}'"))
                        .collect::<Vec<_>>()
                        .join(" and ")
                ),
            })
    }
}

/// Whether a state is a genuine single nucleotide, and therefore usable as-is.
///
/// Strict: exactly one byte, uppercase `A`/`C`/`G`/`T`. Multi-character states
/// (an indel-shaped allele) and lowercase states are relabelled rather than
/// accepted, because the synthetic reference stores exactly one base per site
/// position and a REF wider than one base cannot be written into it.
pub fn is_nucleotide_state(state: &[u8]) -> bool {
    matches!(state, [b'A'] | [b'C'] | [b'G'] | [b'T'])
}

/// The `index`-th label in the relabelling vocabulary, or `None` past
/// [`MAX_LABELLED_STATES`].
///
/// `A`, `C`, `G`, `T`, then the sixteen two-nucleotide words in the same order:
/// `AA`, `AC`, ... `TT`. Index 0 is always the ancestral state's label, so a
/// relabelled REF is always exactly one base.
pub fn nucleotide_label(index: usize) -> Option<String> {
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    if index < BASES.len() {
        Some((BASES[index] as char).to_string())
    } else if index < MAX_LABELLED_STATES {
        let i = index - BASES.len();
        Some(format!("{}{}", BASES[i / 4] as char, BASES[i % 4] as char))
    } else {
        None
    }
}

/// The values that decide a plan.
///
/// `#[serde(default)]` so a report written by an earlier build, missing a field
/// added later, still deserialises to the documented default instead of failing
/// the whole ingest.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanPolicy {
    /// What to do with non-nucleotide allele states. Defaults to
    /// [`AlleleLabelling::RequireNucleotide`], so a binary-model tree sequence is
    /// refused rather than given invented REF/ALT labels.
    pub allele_labelling: AlleleLabelling,
    /// Target fraction of sites written alt-major in the synthetic reference.
    /// `0.0` disables alt-major entirely.
    pub alt_major_fraction: f64,
    /// Seed for the alt-major draw.
    pub alt_major_seed: u64,
}

impl Default for PlanPolicy {
    fn default() -> Self {
        Self {
            allele_labelling: AlleleLabelling::default(),
            alt_major_fraction: DEFAULT_ALT_MAJOR_FRACTION,
            alt_major_seed: DEFAULT_ALT_MAJOR_SEED,
        }
    }
}

impl PlanPolicy {
    /// Reject a policy that cannot be executed.
    ///
    /// Called before any planning rather than at the site that consumes each
    /// field: a NaN fraction would otherwise surface as "no site was ever chosen
    /// alt-major", which looks like a working run.
    pub fn validate(&self) -> Result<()> {
        if !self.alt_major_fraction.is_finite() || !(0.0..=1.0).contains(&self.alt_major_fraction) {
            return Err(TreesError::Config {
                detail: format!(
                    "alt_major_fraction must be a finite value in [0, 1], got {}",
                    self.alt_major_fraction
                ),
            });
        }
        Ok(())
    }

    /// Whether any site should be written alt-major.
    pub fn alt_major_is_enabled(&self) -> bool {
        self.alt_major_fraction > 0.0
    }
}

/// FNV-1a, hand-written.
///
/// Not `std::collections::hash_map::DefaultHasher`: its algorithm is explicitly
/// unspecified and has changed between Rust releases, so a fingerprint written by
/// one build would reject a plan built by another — a mismatch error on two runs
/// that agree perfectly, which is worse than no check at all. FNV-1a is fixed by
/// its specification, trivial to re-implement in another language if the report
/// ever needs to be validated outside Rust, and strong enough for what this is:
/// detecting that two passes saw different inputs, not resisting an adversary.
#[derive(Debug, Clone, Copy)]
pub struct StableHasher {
    state: u64,
}

impl Default for StableHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl StableHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    pub fn new() -> Self {
        Self {
            state: Self::OFFSET_BASIS,
        }
    }

    pub fn write(&mut self, bytes: &[u8]) -> &mut Self {
        for &byte in bytes {
            self.state ^= u64::from(byte);
            self.state = self.state.wrapping_mul(Self::PRIME);
        }
        self
    }

    /// Length-prefixed, so `("AC", "")` and `("A", "C")` hash differently. Without
    /// this, a fingerprint over REF/ALT pairs could not tell an allele-labelling
    /// change from no change at all.
    pub fn write_field(&mut self, bytes: &[u8]) -> &mut Self {
        self.write_u64(bytes.len() as u64);
        self.write(bytes);
        self
    }

    pub fn write_u64(&mut self, value: u64) -> &mut Self {
        self.write(&value.to_be_bytes());
        self
    }

    pub fn finish(&self) -> u64 {
        self.state
    }
}

/// One-shot FNV-1a over a byte string.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = StableHasher::new();
    h.write(bytes);
    h.finish()
}

/// FNV-1a's shape over a multiplier that is not the FNV prime.
///
/// The multiplier is `0x1000_0000_01b3`, one hex digit wider than the specified
/// `0x100_0000_01b3`, so this is a lookalike rather than FNV-1a and gives a
/// different value for every input of one byte or more. It is kept, and kept
/// separate from [`fnv1a64`], because `empiroar-simulation`'s `missingness` folds it
/// into the key each row's mask is drawn from: the constant is part of what a
/// missingness seed
/// *means*, and substituting the specified prime would re-roll every mask every
/// seed has ever produced. Nothing new should use it.
pub fn fnv1a64_wide_prime(bytes: &[u8]) -> u64 {
    const WIDE_PRIME: u64 = 0x1000_0000_01b3;
    let mut hash = StableHasher::OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(WIDE_PRIME);
    }
    hash
}

/// splitmix64: the golden-ratio increment, then the finalisation round.
///
/// The generator's `next()` as specified, but applied to its argument rather than
/// to a state it owns. That is the form `empiroar-simulation`'s `missingness` needs:
/// a mask keyed
/// on `(seed, chrom, row index)` must be a function of those three values and of
/// nothing else, where a generator's `n`th output would additionally depend on how
/// many times it had been drawn — which at a source read concurrently and out of
/// order is not a fixed number.
pub fn splitmix64(x: u64) -> u64 {
    splitmix64_finalize(x.wrapping_add(0x9e37_79b9_7f4a_7c15))
}

/// splitmix64's finalisation round on its own, without the increment.
///
/// The avalanche step, which is all the alt-major draw needs. FNV-1a above is
/// chosen for being stable and cheap, not for avalanche: its output for inputs
/// differing in one low byte — consecutive row indices, which is exactly
/// `empiroar-simulation`'s `AltMajorDraw` call site — differs in a way that a
/// magnitude comparison against a small threshold does not spread evenly. One
/// mixing round makes the draw uniform, which
/// `the_realised_alt_major_rate_matches_the_requested_fraction` measures.
///
/// It differs from [`splitmix64`] by the increment alone, which is not a
/// distinction worth collapsing: without it zero maps to zero, so the two answer
/// differently for every input, and both answers are baked into artefacts on disk.
pub fn splitmix64_finalize(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// A hash over a policy and the plan it produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PlanFingerprint(u64);

impl PlanFingerprint {
    /// Wrap a value read back from a report, so the comparison downstream is
    /// between two fingerprints rather than between two bare integers.
    pub fn from_value(value: u64) -> Self {
        Self(value)
    }

    pub fn value(self) -> u64 {
        self.0
    }
}

/// Hex, because that is how [`TreesError::PlanFingerprintMismatch`] renders
/// the pair a user has to compare.
impl fmt::Display for PlanFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#018x}", self.0)
    }
}

/// Accumulates a [`PlanFingerprint`] while a plan is being built.
///
/// Incremental rather than a hash over a finished plan, so the planner never has
/// to hold the whole plan in a shape convenient for hashing: at tens of millions
/// of rows the fingerprint costs a few bytes of FNV per row and no allocation.
///
/// Rows are hashed with their labels, not merely counted. Two plans can agree on
/// row count and on every position and still disagree about REF — that is exactly
/// what a changed allele-labelling policy does — and such a plan aligned against
/// the other pass's reference would swap alleles on every row.
#[derive(Debug, Clone)]
pub struct PlanFingerprintBuilder {
    hasher: StableHasher,
    rows: u64,
}

impl PlanFingerprintBuilder {
    /// Start a fingerprint for one chromosome's plan.
    ///
    /// The chromosome label is folded in so a reference written for `chr1` cannot
    /// validate a plan built for `chr2`, which is otherwise a plausible mistake in
    /// multi-chromosome mode: identical site tables, different output partition.
    pub fn new(policy: &PlanPolicy, chrom: &str) -> Self {
        let mut hasher = StableHasher::new();
        // A version tag, so a future change to what the fingerprint covers
        // invalidates old reports loudly instead of comparing incomparable hashes.
        hasher.write_field(b"empiroar-simulation/plan-fingerprint/1");
        hasher.write_field(chrom.as_bytes());
        hasher.write_field(policy.allele_labelling.as_str().as_bytes());
        // The bit pattern, not a formatted string: no rounding to choose, and
        // `validate` has already ruled out the NaN whose bits would be ambiguous.
        hasher.write_u64(policy.alt_major_fraction.to_bits());
        hasher.write_u64(policy.alt_major_seed);
        Self { hasher, rows: 0 }
    }

    /// Fold in one planned row, in emission order.
    pub fn observe_row(&mut self, pos: u32, ref_allele: &str, alt_allele: &str) -> &mut Self {
        self.hasher.write_u64(u64::from(pos));
        self.hasher.write_field(ref_allele.as_bytes());
        self.hasher.write_field(alt_allele.as_bytes());
        self.rows += 1;
        self
    }

    /// Rows folded in so far.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// Close the fingerprint with the facts that are only known at the end.
    pub fn finish(mut self, positions: &PositionIrregularity) -> PlanFingerprint {
        self.hasher.write_u64(self.rows);
        self.hasher.write_u64(positions.bumped_sites);
        self.hasher.write_u64(u64::from(positions.max_bump_bp));
        PlanFingerprint(self.hasher.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fingerprint_of(policy: &PlanPolicy) -> PlanFingerprint {
        let mut b = PlanFingerprintBuilder::new(policy, "chr1");
        b.observe_row(10, "A", "T");
        b.observe_row(50, "C", "G");
        b.finish(&PositionIrregularity {
            bumped_sites: 1,
            max_bump_bp: 2,
        })
    }

    /// The value is pinned so that changing the hash function, the field order or
    /// the length prefixing fails here rather than in a user's second pass six
    /// months later. Pinned over [`PlanPolicy::default`] rather than over an
    /// explicit policy, so a change to what an unconfigured run plans also has to
    /// be made on purpose.
    ///
    /// Two reasons this fails, and they need different fixes. A change to what the
    /// fingerprint *covers* — the hash, the fields, the order — makes old reports
    /// incomparable, and the version tag in `PlanFingerprintBuilder::new` must be
    /// bumped in the same change. A change to `PlanPolicy::default` does not: a
    /// report still means exactly what it meant, it is simply a different policy
    /// that is reached by default, so only this constant moves.
    #[test]
    fn the_fingerprint_of_a_known_plan_is_a_pinned_constant() {
        assert_eq!(
            fingerprint_of(&PlanPolicy::default()).value(),
            0xa64f_1ba7_c697_9667
        );
    }

    /// The default must not be the arm that invents REF and ALT. A relabelled row
    /// is indistinguishable from a real one downstream, so a cohort from a binary
    /// mutation model — whose states are `"0"`/`"1"` — has to be refused rather
    /// than silently labelled `A`/`C`.
    #[test]
    fn the_default_labelling_refuses_to_invent_alleles() {
        assert_eq!(
            AlleleLabelling::default(),
            AlleleLabelling::RequireNucleotide
        );
    }

    /// `FromStr` and serde must accept the same two strings: a value copied out of
    /// a reference report has to work as a flag value, and a flag value has to
    /// name the policy the report will record.
    #[test]
    fn the_labelling_parses_from_exactly_the_spellings_serde_writes() {
        for labelling in [
            AlleleLabelling::RequireNucleotide,
            AlleleLabelling::RelabelNonNucleotide,
        ] {
            let json = serde_json::to_string(&labelling).expect("serialise");
            let spelling = json.trim_matches('"');
            assert_eq!(spelling, labelling.to_string());
            assert_eq!(
                spelling.parse::<AlleleLabelling>().expect("parse"),
                labelling
            );
        }
        // Whitespace only, because a shell-quoted value picks up spaces far more
        // often than it picks up a different case convention.
        assert_eq!(
            " require-nucleotide ".parse::<AlleleLabelling>().ok(),
            Some(AlleleLabelling::RequireNucleotide)
        );
    }

    /// An unknown value must list both spellings: the caller reaching this has a
    /// typo or the wrong vocabulary, and neither is fixable from "unknown".
    #[test]
    fn an_unknown_labelling_names_both_accepted_spellings() {
        let err = "RelabelNonNucleotide"
            .parse::<AlleleLabelling>()
            .expect_err("not a serde spelling");
        let message = err.to_string();
        assert!(message.contains("require-nucleotide"), "{message}");
        assert!(message.contains("relabel-non-nucleotide"), "{message}");
    }

    #[test]
    fn a_fingerprint_round_trips_through_its_value_and_through_json() {
        let fp = fingerprint_of(&PlanPolicy::default());
        assert_eq!(PlanFingerprint::from_value(fp.value()), fp);
        let json = serde_json::to_string(&fp).expect("serialise");
        assert_eq!(json, fp.value().to_string(), "transparent over the u64");
        assert_eq!(
            serde_json::from_str::<PlanFingerprint>(&json).expect("deserialise"),
            fp
        );
    }

    #[test]
    fn the_same_inputs_in_the_same_order_always_give_the_same_value() {
        let p = PlanPolicy::default();
        assert_eq!(fingerprint_of(&p), fingerprint_of(&p));
    }

    #[test]
    fn a_policy_differing_in_one_field_gets_a_different_fingerprint() {
        let base = PlanPolicy::default();
        let other_fraction = PlanPolicy {
            alt_major_fraction: 0.02,
            ..base
        };
        let other_seed = PlanPolicy {
            alt_major_seed: base.alt_major_seed ^ 1,
            ..base
        };
        let other_labelling = PlanPolicy {
            allele_labelling: AlleleLabelling::RelabelNonNucleotide,
            ..base
        };
        let base_fp = fingerprint_of(&base);
        for changed in [other_fraction, other_seed, other_labelling] {
            assert_ne!(
                base_fp,
                fingerprint_of(&changed),
                "policy {changed:?} must not share the default's fingerprint"
            );
        }
    }

    /// The mismatch this exists to catch: same positions, same row count,
    /// different REF. A count-only fingerprint would pass.
    #[test]
    fn relabelled_alleles_change_the_fingerprint_even_at_identical_positions() {
        let p = PlanPolicy::default();
        let clean = PositionIrregularity::default();
        let mut a = PlanFingerprintBuilder::new(&p, "chr1");
        a.observe_row(10, "A", "T");
        let mut b = PlanFingerprintBuilder::new(&p, "chr1");
        b.observe_row(10, "A", "C");
        assert_ne!(a.finish(&clean), b.finish(&clean));
    }

    #[test]
    fn the_chromosome_label_and_the_row_count_are_both_in_the_fingerprint() {
        let p = PlanPolicy::default();
        let clean = PositionIrregularity::default();
        let one_row = {
            let mut b = PlanFingerprintBuilder::new(&p, "chr1");
            b.observe_row(10, "A", "T");
            b.finish(&clean)
        };
        let two_rows = {
            let mut b = PlanFingerprintBuilder::new(&p, "chr1");
            b.observe_row(10, "A", "T");
            b.observe_row(11, "A", "T");
            b.finish(&clean)
        };
        let other_chrom = {
            let mut b = PlanFingerprintBuilder::new(&p, "chr2");
            b.observe_row(10, "A", "T");
            b.finish(&clean)
        };
        assert_ne!(one_row, two_rows);
        assert_ne!(one_row, other_chrom);
    }

    /// Position irregularity is part of the agreement, not commentary on it: two
    /// runs that bumped different numbers of sites did not lay out the same
    /// chromosome even if the rows they kept happen to match.
    #[test]
    fn the_position_irregularity_counters_are_in_the_fingerprint() {
        let p = PlanPolicy::default();
        let mut a = PlanFingerprintBuilder::new(&p, "chr1");
        a.observe_row(10, "A", "T");
        let mut b = PlanFingerprintBuilder::new(&p, "chr1");
        b.observe_row(10, "A", "T");
        assert_ne!(
            a.finish(&PositionIrregularity::default()),
            b.finish(&PositionIrregularity {
                bumped_sites: 1,
                max_bump_bp: 1
            })
        );
    }

    #[test]
    fn a_policy_round_trips_through_json_and_tolerates_a_missing_field() {
        // Every field off its default, so a serialiser that dropped one is caught.
        let p = PlanPolicy {
            allele_labelling: AlleleLabelling::RelabelNonNucleotide,
            alt_major_fraction: 0.25,
            alt_major_seed: 7,
        };
        let json = serde_json::to_string(&p).expect("serialise");
        assert_eq!(
            serde_json::from_str::<PlanPolicy>(&json).expect("deserialise"),
            p
        );
        let partial: PlanPolicy =
            serde_json::from_str(r#"{"alt_major_seed":7}"#).expect("missing fields default");
        assert_eq!(
            partial,
            PlanPolicy {
                alt_major_seed: 7,
                ..PlanPolicy::default()
            }
        );
    }

    #[test]
    fn an_out_of_range_alt_major_fraction_is_rejected() {
        for bad in [-0.1, 1.5, f64::NAN] {
            let p = PlanPolicy {
                alt_major_fraction: bad,
                ..PlanPolicy::default()
            };
            assert!(
                matches!(p.validate(), Err(TreesError::Config { .. })),
                "fraction {bad} must be rejected"
            );
        }
        assert!(PlanPolicy::default().validate().is_ok());
        assert!(!PlanPolicy {
            alt_major_fraction: 0.0,
            ..PlanPolicy::default()
        }
        .alt_major_is_enabled());
    }

    #[test]
    fn the_label_vocabulary_is_distinct_ordered_and_bounded() {
        let labels: Vec<String> = (0..MAX_LABELLED_STATES)
            .map(|i| nucleotide_label(i).expect("within the cap"))
            .collect();
        assert_eq!(&labels[..5], &["A", "C", "G", "T", "AA"]);
        assert_eq!(labels.last().map(String::as_str), Some("TT"));
        let mut sorted = labels.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), labels.len(), "labels must be distinct");
        assert!(nucleotide_label(MAX_LABELLED_STATES).is_none());
    }

    #[test]
    fn only_a_single_upper_case_base_counts_as_a_nucleotide_state() {
        for good in [&b"A"[..], b"C", b"G", b"T"] {
            assert!(is_nucleotide_state(good));
        }
        for bad in [&b""[..], b"0", b"1", b"a", b"AC", b"N"] {
            assert!(!is_nucleotide_state(bad), "{bad:?} is not a nucleotide");
        }
    }

    /// The offset basis is the FNV-1a constant, which is the cheapest available
    /// check that this is the specified function and not a lookalike.
    #[test]
    fn the_stable_hash_is_fnv_1a() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
    }

    /// The wide-prime hash is pinned separately because it is *not* FNV-1a and must
    /// not be quietly converted into it: `empiroar-simulation`'s `missingness` keys
    /// every mask on
    /// it, so these three values are what a missingness seed means. Substituting the
    /// specified prime fails here rather than in a user's rerun.
    #[test]
    fn the_wide_prime_hash_is_frozen_and_is_not_fnv_1a() {
        assert_eq!(fnv1a64_wide_prime(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64_wide_prime(b"a"), 0xaf74_d84c_8601_ec8c);
        assert_eq!(fnv1a64_wide_prime(b"chr1"), 0x36f8_eb91_0b80_c61f);
        for input in [&b"a"[..], b"chr1", b"foobar"] {
            assert_ne!(
                fnv1a64_wide_prime(input),
                fnv1a64(input),
                "{input:?} must distinguish the two multipliers"
            );
        }
    }

    /// The published splitmix64 output sequence for seed 0, which is the cheapest
    /// available check that the increment and the two multipliers are the specified
    /// ones. The values are the generator's first three draws, so a caller chaining
    /// `splitmix64` gets the same stream the algorithm's name promises.
    #[test]
    fn the_mixer_is_splitmix64() {
        const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
        assert_eq!(splitmix64(0), 0xe220_a839_7b1d_cdaf);
        assert_eq!(splitmix64(GAMMA), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(splitmix64(GAMMA.wrapping_mul(2)), 0x06c4_5d18_8009_454f);
    }

    /// The finalisation round is the same function minus the increment, and the two
    /// are not interchangeable: zero is a fixed point of one and not of the other,
    /// and the alt-major draw's site selection is pinned to the version without.
    #[test]
    fn the_finalisation_round_is_splitmix64_without_the_increment() {
        const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
        for x in [0u64, 1, 7, u64::MAX, 0x5a17_4d41_4a4f_5200] {
            assert_eq!(splitmix64_finalize(x.wrapping_add(GAMMA)), splitmix64(x));
            assert_ne!(splitmix64_finalize(x), splitmix64(x));
        }
        assert_eq!(
            splitmix64_finalize(0),
            0,
            "no increment to lift zero off zero"
        );
        assert_eq!(splitmix64_finalize(1), 0x5692_161d_100b_05e5);
    }
}
