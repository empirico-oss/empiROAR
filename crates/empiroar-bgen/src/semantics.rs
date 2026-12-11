//! Turning BGEN probabilities into ROAR's four hard-call states.
//!
//! **This is the module where a wrong answer is a silently wrong scientific
//! result.** Nothing downstream can detect a mis-scaled probability or a
//! mis-ordered genotype vector: the calls have the right shape, the row counts
//! are right, and every association computed from them is wrong. Its test table
//! is the specification, and the literals in it are computed by hand from the
//! BGEN v1.2 document rather than from this code.
//!
//! # What BGEN offers and what ROAR stores
//!
//! BGEN stores a probability distribution per sample. ROAR stores three roaring
//! bitmaps — het, hom-alt, missing, with hom-ref implicit. There is no slot for
//! a probability, so a rule has to reduce one to the other, and the rule is a
//! scientific choice rather than an implementation detail. A BGEN can supply
//! `probability` and `dosage` and never `file`, and there is no default: the
//! caller chooses through [`resolve_hard_calls`]. The rule is recorded with the
//! dataset and hashed into the sidecar fingerprint, so a cache built under one is
//! never read under the other.
//!
//! # Ploidy is a parameter, never an assumption
//!
//! Layout 2 stores per-sample ploidy, and chrX/chrY/chrM routinely carry haploid
//! samples. A kernel that hardcodes two turns a haploid ALT call into a het,
//! which is not merely imprecise — it changes the allele count the variant
//! contributes. The arithmetic therefore goes through
//! [`empiroar_core::genotype_calling::collapse_by_alt_count`], which takes
//! ploidy as an argument.

use empiroar_core::genotype_calling::{collapse_by_alt_count, floored_argmax, HardCall};
use empiroar_core::hard_call_rule::{
    expected_alt_copies, nearest_dosage, resolve_hard_call_rule, DosageEvidence, DosageWindows,
    HardCallChoice, HardCallRule, HardCallRuleError, RuleSupport, SourceField,
};
use empiroar_genotype_io::sidecar::fnv1a64;
use serde::{Deserialize, Serialize};

use crate::error::{BgenError, BgenResult};

/// Probabilities are stored to limited precision, so a vector that should sum to
/// one can exceed it slightly. Allowed on the upper bound only.
const PROBABILITY_TOLERANCE: f32 = 1e-3;

/// What every BGEN file can supply: both rules read the probabilities, and there
/// are no stored hard calls.
const BGEN_RULES: RuleSupport = RuleSupport {
    file: Err("a BGEN file stores genotype probabilities, not hard calls"),
    probability: Ok(SourceField::Probabilities),
    dosage: Ok(SourceField::Probabilities),
};

/// Resolve the caller's choice for the BGEN input named `input`.
///
/// Every BGEN stores genotype probabilities, so the absence of a choice is
/// refused with the rules a BGEN can supply, and `file` is refused because there
/// are no stored hard calls to use.
pub fn resolve_hard_calls(
    input: &str,
    choice: Option<HardCallChoice>,
) -> Result<HardCallRule, HardCallRuleError> {
    resolve_hard_call_rule(
        input,
        Some(&DosageEvidence::new("genotype probabilities")),
        &BGEN_RULES,
        choice,
    )
}

/// A resolved rule as the decoder applies it: built once per run, `Copy`, and
/// matched per sample.
///
/// The two rules genuinely disagree, and the divergence is pinned by test rather
/// than described in prose: for `(0.35, 0, 0.65)` the most probable genotype is
/// hom-alt while the expected dosage 1.3 is nearest het.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CallRule {
    /// The most probable genotype, if its probability is at least the floor.
    Probability { min_probability: f32 },
    /// The whole genotype nearest the expected ALT dosage, within the windows.
    Dosage(DosageWindows),
}

impl CallRule {
    /// The decoder's form of `choice`, which [`resolve_hard_calls`] has accepted.
    pub(crate) fn of(choice: HardCallChoice) -> Self {
        match choice {
            HardCallChoice::Probability { min_probability } => {
                Self::Probability { min_probability }
            }
            HardCallChoice::Dosage {
                max_dosage_distance,
            } => Self::Dosage(DosageWindows::new(max_dosage_distance)),
            HardCallChoice::File => unreachable!("resolve_hard_calls refuses file for a BGEN"),
        }
    }
}

/// What a non-literal allele should do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SymbolicAllelePolicy {
    /// Refuse the file, naming the variant. The default: an allele ROAR cannot
    /// store is more likely a sign the wrong file was passed than something to
    /// drop silently.
    #[default]
    Error,
    /// Drop the ALT, counting it in the ingest report.
    Skip,
}

/// Everything about a decode that changes which rows come out, or what they say.
///
/// Every field here is hashed into [`Self::policy_fingerprint`], because a
/// sidecar's row counts are a function of these options and reading one built
/// under a different policy would resolve ordinals to the wrong variants.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BgenDecodeOptions {
    /// How probabilities become calls, from [`resolve_hard_calls`]. There is no
    /// default, so planning refuses `None`.
    pub hard_calls: Option<HardCallRule>,
    /// What to do with an allele ROAR cannot store.
    pub symbolic_allele: SymbolicAllelePolicy,
}

impl BgenDecodeOptions {
    /// A digest of everything that changes the decode.
    ///
    /// The rule enters as its canonical fragment, so thresholds equal to six
    /// decimals digest the same however they were parsed.
    pub fn policy_fingerprint(&self) -> String {
        let hard_calls = self.hard_calls.map_or_else(
            || "none".to_string(),
            |rule| rule.choice().fingerprint_fragment(),
        );
        let canonical = format!(
            "hard_calls={hard_calls};symbolic={:?}",
            self.symbolic_allele
        );
        format!("{:016x}", fnv1a64(canonical.as_bytes()))
    }
}

/// Reads values of `bits` width, least-significant-bit first, contiguously.
///
/// BGEN packs probabilities with no per-sample byte alignment, so a reader that
/// re-aligns between samples silently permutes every value after the first
/// non-multiple-of-8 depth. Trailing padding bits in the final byte are ignored.
pub struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    /// Read one `bits`-wide value, or `None` if the payload is exhausted.
    ///
    /// `bits` is `1..=32`, so the accumulator is a `u64` and no shift can
    /// overflow it.
    #[inline]
    pub fn read(&mut self, bits: u8) -> Option<u64> {
        let bits = bits as usize;
        if self.bit_pos + bits > self.bytes.len() * 8 {
            return None;
        }
        let mut value: u64 = 0;
        let mut taken = 0usize;
        while taken < bits {
            let byte_index = (self.bit_pos + taken) / 8;
            let bit_offset = (self.bit_pos + taken) % 8;
            let available = 8 - bit_offset;
            let wanted = (bits - taken).min(available);
            let mask = if wanted == 8 {
                0xFFu8
            } else {
                ((1u16 << wanted) - 1) as u8
            };
            let chunk = (self.bytes[byte_index] >> bit_offset) & mask;
            value |= (chunk as u64) << taken;
            taken += wanted;
        }
        self.bit_pos += bits;
        Some(value)
    }
}

/// The number of unordered genotypes over `alleles` alleles at `ploidy`.
///
/// `C(ploidy + alleles - 1, alleles - 1)`, computed with checked arithmetic so a
/// hostile or corrupt `(ploidy, alleles)` pair reports an error instead of
/// wrapping into a small number that then passes a length check.
pub fn unphased_genotype_count(ploidy: usize, alleles: usize) -> Option<usize> {
    if alleles == 0 {
        return None;
    }
    let k = alleles - 1;
    let n = ploidy.checked_add(k)?;
    // C(n, k) built multiplicatively; each step stays exact because the running
    // product is divisible by the step index.
    let mut result: usize = 1;
    for i in 1..=k {
        result = result.checked_mul(n - k + i)? / i;
        if result > MAX_GENOTYPES {
            return None;
        }
    }
    Some(result)
}

/// A ceiling on the genotype vector a single sample may have.
///
/// Multiallelic sites at high ploidy have a combinatorially large genotype
/// space; anything near this bound is corruption rather than data, and the point
/// is to fail before allocating rather than after.
const MAX_GENOTYPES: usize = 1 << 20;

/// Copies of `target` in each unphased genotype, in the colex order BGEN stores.
///
/// The order is defined recursively: the genotypes of ploidy `Z` over alleles
/// `0..=m` are, for each `m` ascending, the genotypes of ploidy `Z-1` over
/// `0..=m` with `m` appended. That reproduces the spec's own worked example for
/// three alleles at ploidy three exactly, which is what
/// `the_colex_order_matches_the_specifications_worked_example` pins.
pub fn alt_copies_in_colex_order(
    ploidy: usize,
    alleles: usize,
    target: usize,
    out: &mut Vec<u8>,
) -> BgenResult<()> {
    out.clear();
    let expected = unphased_genotype_count(ploidy, alleles).ok_or_else(|| {
        BgenError::Malformed(format!(
            "a genotype space of ploidy {ploidy} over {alleles} alleles is too large to decode"
        ))
    })?;
    out.reserve(expected);
    emit_colex(ploidy, alleles.saturating_sub(1), target, 0, out);
    Ok(())
}

fn emit_colex(remaining: usize, max_allele: usize, target: usize, count: u8, out: &mut Vec<u8>) {
    if remaining == 0 {
        out.push(count);
        return;
    }
    for allele in 0..=max_allele {
        emit_colex(
            remaining - 1,
            allele,
            target,
            count + u8::from(allele == target),
            out,
        );
    }
}

/// Reusable buffers so decoding a batch allocates nothing per sample.
#[derive(Debug, Default)]
pub struct DecodeScratch {
    probabilities: Vec<Option<f32>>,
    alt_copies: Vec<u8>,
    /// Copies of REF per genotype, so a genotype carrying another ALT is told
    /// apart from one carrying only REF and the target.
    ref_copies: Vec<u8>,
    /// The `(ploidy, alleles, target)` the two tables were built for.
    alt_copies_key: Option<(usize, usize, usize)>,
}

impl DecodeScratch {
    pub fn new() -> Self {
        Self::default()
    }

    /// The colex target- and REF-copy tables and the argmax buffer, borrowed
    /// disjointly.
    ///
    /// Returned together because every caller needs them at once and they are
    /// separate fields; handing back one at a time would alias `self`. The tables
    /// are rebuilt only when the shape changes, and a cohort is overwhelmingly one
    /// ploidy and two alleles, so that is once per batch rather than per sample.
    fn tables(
        &mut self,
        ploidy: usize,
        alleles: usize,
        target: usize,
    ) -> BgenResult<(ColexCopies<'_>, &mut Vec<Option<f32>>)> {
        let key = (ploidy, alleles, target);
        if self.alt_copies_key != Some(key) {
            alt_copies_in_colex_order(ploidy, alleles, target, &mut self.alt_copies)?;
            alt_copies_in_colex_order(ploidy, alleles, 0, &mut self.ref_copies)?;
            self.alt_copies_key = Some(key);
        }
        Ok((
            ColexCopies {
                target: &self.alt_copies,
                reference: &self.ref_copies,
            },
            &mut self.probabilities,
        ))
    }
}

/// Copies of the target ALT and of REF in each genotype, in colex order.
#[derive(Clone, Copy)]
struct ColexCopies<'a> {
    target: &'a [u8],
    reference: &'a [u8],
}

impl ColexCopies<'_> {
    fn len(&self) -> usize {
        self.target.len()
    }

    /// The call genotype `index` makes for the target ALT: missing when it
    /// carries any other ALT, which is neither "none" nor "some" of this one.
    #[inline]
    fn call(&self, index: usize, ploidy: usize) -> HardCall {
        let target = self.target[index] as usize;
        if target + self.reference[index] as usize != ploidy {
            return HardCall::Missing;
        }
        collapse_by_alt_count(target, ploidy)
    }
}

/// Decode one sample's unphased probabilities into a call for `target_alt`.
///
/// `values` are the stored probabilities for this sample; the final genotype's
/// probability is inferred as one minus their sum, which is how BGEN saves a
/// value per sample.
pub fn call_unphased(
    rule: CallRule,
    scratch: &mut DecodeScratch,
    values: &[f32],
    ploidy: usize,
    alleles: usize,
    target_alt: usize,
) -> BgenResult<HardCall> {
    if ploidy == 0 {
        return Ok(HardCall::Missing);
    }
    let (copies, probabilities) = scratch.tables(ploidy, alleles, target_alt)?;
    let genotype_count = copies.len();
    if values.len() + 1 != genotype_count {
        return Err(BgenError::Malformed(format!(
            "a sample at ploidy {ploidy} over {alleles} alleles stores {} probabilities, but \
             {} were read",
            genotype_count - 1,
            values.len()
        )));
    }

    let sum: f32 = values.iter().sum();
    let inferred = (1.0 - sum).max(0.0);

    probabilities.clear();
    probabilities.extend(values.iter().map(|v| Some(*v)));
    probabilities.push(Some(inferred));
    debug_assert_eq!(probabilities.len(), genotype_count);

    resolve_unphased(rule, probabilities, copies, ploidy)
}

/// Decode one sample from a *complete* unphased probability vector.
///
/// Layout 1 stores all three diploid biallelic probabilities explicitly rather
/// than inferring the last, so it has nothing to reconstruct and would only lose
/// precision if it re-derived one.
pub fn call_unphased_complete(
    rule: CallRule,
    scratch: &mut DecodeScratch,
    probabilities: &[f32],
    ploidy: usize,
    alleles: usize,
    target_alt: usize,
) -> BgenResult<HardCall> {
    if ploidy == 0 {
        return Ok(HardCall::Missing);
    }
    let (copies, buffer) = scratch.tables(ploidy, alleles, target_alt)?;
    if probabilities.len() != copies.len() {
        return Err(BgenError::Malformed(format!(
            "a sample at ploidy {ploidy} over {alleles} alleles has {} genotypes, but {} \
             probabilities were read",
            copies.len(),
            probabilities.len()
        )));
    }
    buffer.clear();
    buffer.extend(probabilities.iter().map(|v| Some(*v)));
    resolve_unphased(rule, buffer, copies, ploidy)
}

/// Apply the configured rule to a complete probability vector.
fn resolve_unphased(
    rule: CallRule,
    probabilities: &[Option<f32>],
    copies: ColexCopies<'_>,
    ploidy: usize,
) -> BgenResult<HardCall> {
    match rule {
        CallRule::Probability { min_probability } => {
            let winner = floored_argmax(probabilities, min_probability, PROBABILITY_TOLERANCE)
                .map_err(|e| {
                    BgenError::Malformed(format!(
                        "genotype probability {} at index {} is outside [0, 1]; the \
                             block's bit depth or its allele count is being read wrongly",
                        e.value, e.index
                    ))
                })?;
            Ok(match winner {
                None => HardCall::Missing,
                Some(index) => copies.call(index, ploidy),
            })
        }
        CallRule::Dosage(windows) => {
            // The windows are defined on a diploid 0..2 scale, so a non-diploid
            // sample is rescaled onto it rather than compared against edges that
            // mean nothing at its ploidy.
            let scaled = expected_alt_copies(probabilities, copies.target) * 2.0 / ploidy as f32;
            Ok(nearest_dosage(scaled, &windows))
        }
    }
}

/// Decode one sample's phased probabilities into a call for `target_alt`.
///
/// Phased data stores one probability per allele (bar the last) per haplotype.
/// Each haplotype is called independently and the ALT copies are counted, which
/// is the natural reading of "this haplotype carries allele k". Under the
/// probability rule a haplotype that fails the floor makes the whole call
/// missing: a genotype with one confident and one unknown haplotype is not a
/// confident genotype.
pub fn call_phased(
    rule: CallRule,
    scratch: &mut DecodeScratch,
    values: &[f32],
    ploidy: usize,
    alleles: usize,
    target_alt: usize,
) -> BgenResult<HardCall> {
    if ploidy == 0 {
        return Ok(HardCall::Missing);
    }
    let per_haplotype = alleles - 1;
    if values.len() != ploidy * per_haplotype {
        return Err(BgenError::Malformed(format!(
            "a phased sample at ploidy {ploidy} over {alleles} alleles stores {} \
             probabilities, but {} were read",
            ploidy * per_haplotype,
            values.len()
        )));
    }

    match rule {
        CallRule::Probability { min_probability } => {
            let mut copies = 0usize;
            for haplotype in 0..ploidy {
                let slice = &values[haplotype * per_haplotype..(haplotype + 1) * per_haplotype];
                let sum: f32 = slice.iter().sum();
                let probabilities = &mut scratch.probabilities;
                probabilities.clear();
                probabilities.extend(slice.iter().map(|v| Some(*v)));
                probabilities.push(Some((1.0 - sum).max(0.0)));

                let winner = floored_argmax(probabilities, min_probability, PROBABILITY_TOLERANCE)
                    .map_err(|e| {
                        BgenError::Malformed(format!(
                            "haplotype probability {} at index {} is outside [0, 1]",
                            e.value, e.index
                        ))
                    })?;
                match winner {
                    None => return Ok(HardCall::Missing),
                    Some(allele) if allele == target_alt => copies += 1,
                    Some(_) => {}
                }
            }
            Ok(collapse_by_alt_count(copies, ploidy))
        }
        CallRule::Dosage(windows) => {
            let mut dosage = 0.0f32;
            for haplotype in 0..ploidy {
                let slice = &values[haplotype * per_haplotype..(haplotype + 1) * per_haplotype];
                if target_alt < per_haplotype {
                    dosage += slice[target_alt];
                } else {
                    let sum: f32 = slice.iter().sum();
                    dosage += (1.0 - sum).max(0.0);
                }
            }
            let scaled = dosage * 2.0 / ploidy as f32;
            Ok(nearest_dosage(scaled, &windows))
        }
    }
}
