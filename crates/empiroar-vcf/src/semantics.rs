//! Every decision about what a VCF genotype *means* lives here, and nowhere else.
//!
//! This module is deliberately the only place in `empiroar-vcf` that reads a
//! `FORMAT` field. Everything else — the index, the plan, the batch source —
//! treats a record as an opaque thing that yields some number of rows and some
//! bitmaps. That containment is the point: the scientific content of a VCF
//! ingest is a few dozen branches, and they are all below.
//!
//! # What ROAR can hold, and what it therefore forces
//!
//! [`ETXRoaringGenotype`] is three bitmaps over sample index — `hets`,
//! `encoded_homs`, `missings` — with hom-ref implicit as the complement of
//! their union. There is no dosage slot, no phase slot, no third-allele slot,
//! and no "uncertain" slot. Every rule here follows from that:
//!
//! - Dosages (`DS`) and posteriors (`GP`) are **hard-called**, irreversibly.
//! - Phase is **dropped**: `0|1` and `0/1` decode identically.
//! - Multiallelic sites are **split**, one row per ALT (see
//!   [`MultiallelicPolicy`]).
//! - A call we are not confident about becomes **missing**, because missing is
//!   the only way to say "no call" in this representation.
//!
//! # Hard calls
//!
//! [`VcfDecodeOptions::hard_calls`] names one rule and the one `FORMAT` field it
//! reads, for the whole run: `file` reads `GT`, `probability` reads `GP`, and
//! `dosage` reads `DS`, or the expected dosage from `GP` when the header
//! declares no `DS`. The field is resolved once per shard from what its header
//! declares ([`DeclaredFields`]), never per record or per sample, so every row
//! of a dataset is called the same way. A record that lacks the field is
//! refused by the index pass before anything is written.
//!
//! # Reading this module as a specification
//!
//! `DS` is read through noodles' untyped [`Series`] escape hatch because
//! noodles-vcf has no `DS` key constant — `DS` is a de-facto convention of
//! imputation tools, not a reserved VCF key. That path sits outside noodles'
//! typed stability guarantees, so a noodles upgrade could change its behaviour
//! without a compile error. The test table at the bottom of this file is the
//! specification; treat a change to it as a change to the science.

use std::error;
use std::fmt;

use empiroar_core::genotype_calling::{
    collapse_by_alt_count, diploid_genotype_alleles, diploid_genotype_count, floored_argmax,
    is_literal_bases,
};
use empiroar_core::hard_call_rule::{
    expected_alt_copies, nearest_dosage, resolve_hard_call_rule, DosageEvidence, DosageWindows,
    HardCallChoice, HardCallRule, HardCallRuleError, RuleSupport, SourceField,
};

use croaring::Bitmap;
use empiroar_core::chromosome;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use noodles::vcf::header::record::value::map::format::Number;
use noodles::vcf::variant::record_buf::samples::sample::value::Array;
use noodles::vcf::variant::record_buf::samples::sample::Value;
use noodles::vcf::variant::record_buf::samples::Series;
use noodles::vcf::variant::RecordBuf;
use noodles::vcf::Header;
use serde::{Deserialize, Serialize};

/// Slack allowed above `1.0` when validating a `GP` value.
///
/// Covers writers that round to three decimals. It is deliberately far too
/// small to admit a phred-scaled `GP` (see [`DecodeErrorKind::GpNotProbability`]).
pub const GP_VALUE_TOLERANCE: f32 = 1.0e-3;

/// The name a decoder gives its input when refusing a rule it cannot apply.
const VCF_INPUT: &str = "--from vcf";

/// What to do with a record carrying more than one ALT allele.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum MultiallelicPolicy {
    /// One ROAR row per ALT allele, other ALTs folded into REF in the emitted
    /// call — `bcftools norm -m-any` semantics.
    ///
    /// Forced by storage, not chosen: `ETXRoaringGenotype` has no third-allele
    /// slot and the schema carries one `alt` string per row, so a 3-ALT site
    /// cannot be represented as one row without discarding two alleles.
    #[default]
    #[value(name = "split")]
    SplitToBiallelic,
    /// Keep only the first ALT; the rest are dropped and counted in the
    /// conversion report. The one policy that loses data by design.
    FirstAltOnly,
    /// Refuse to convert a multiallelic record at all.
    Error,
}

/// What to do with an ALT that is not a literal base sequence.
///
/// Symbolic (`<DEL>`, `<*>`), structural-breakend (`]chr1:100]A`), and
/// overlapping-deletion (`*`) ALTs are valid VCF but unrepresentable in ROAR,
/// whose `alt` column is a base string that downstream joins parse as one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum SymbolicAltPolicy {
    /// Abort the run. Default: a `*` written into the `alt` column would flow
    /// silently into every downstream join keyed on `chrom:pos:REF:ALT`.
    #[default]
    Error,
    /// Drop the offending ALT's row, counting it in the conversion report.
    Skip,
}

/// What to do with a record whose `CHROM` is not a chromosome ROAR recognises.
///
/// GRCh38 call sets routinely carry unplaced contigs, alt scaffolds, decoys and
/// HLA haplotypes alongside the primary assembly.
/// [`empiroar_core::chromosome::canonical`] maps only `1..22`, `X`, `Y` and `M`,
/// and the parquet partition layer refuses anything else, so such a record
/// cannot be stored whatever we decide here — the only question is whether the
/// run stops or the record is dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum UnknownContigPolicy {
    /// Abort the run, naming the contig. Default, and what the PLINK ingest path
    /// already does with an unrecognised `BIM` chromosome — an ingest that
    /// silently kept 3.1 billion of 3.2 billion bases is worse than one that
    /// refuses until the caller says which they meant.
    #[default]
    Error,
    /// Drop every row the record would have produced, counting it in the
    /// conversion report. What a whole-genome call set needs in practice.
    Skip,
}

/// How to interpret a call whose ploidy is not two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum PloidyPolicy {
    /// Any ploidy is accepted and collapsed by ALT-allele count: no copy of the
    /// target ALT is hom-ref, every copy is hom-alt, a mixture is het.
    ///
    /// Default. On a haploid call this makes `1` hom-alt and `0` hom-ref, which
    /// is the convention PLINK uses for male chrX/chrY and is what keeps
    /// allele-frequency arithmetic consistent between the two formats.
    #[default]
    Collapse,
    /// As [`Self::Collapse`] for ploidy two, but a haploid call becomes
    /// missing rather than a homozygote.
    ///
    /// For cohorts where the caller emitted haploid records on the pseudo-
    /// autosomal region and a spurious hom-alt would bias chrX association.
    HaploidAsMissing,
    /// Anything other than a diploid call aborts the run.
    DiploidOnly,
}

/// How to interpret a partially-missing call such as `./1`.
///
/// PLINK 2's `--vcf-half-call` defaults to `error`; we default to
/// [`Self::Missing`] instead, because a bulk ingest of thousands of shards
/// should not be destroyed by one site while still never inventing a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum HalfCallPolicy {
    /// The whole call is missing. Honest: the genotype genuinely is not known.
    #[default]
    Missing,
    /// Treat the missing allele as REF, so `./1` becomes a het.
    Reference,
    /// Abort the run.
    Error,
}

/// Every knob that changes what a VCF byte means.
///
/// Hashed into the sidecar fingerprint via [`Self::policy_fingerprint`]: a
/// persisted row-anchor table counts rows under one policy and is invalid under
/// any other.
#[derive(Debug, Clone, PartialEq)]
pub struct VcfDecodeOptions {
    /// The rule every row is called by, and the `FORMAT` field it reads.
    /// `file` reading `GT` by default; a plan replaces it with the rule it
    /// resolves from the user's choice and the shards' headers.
    pub hard_calls: HardCallRule,
    /// Multiallelic handling.
    pub multiallelic: MultiallelicPolicy,
    /// Non-literal ALT handling.
    pub symbolic_alt: SymbolicAltPolicy,
    /// Unrecognised-`CHROM` handling.
    pub unknown_contig: UnknownContigPolicy,
    /// Non-diploid handling.
    pub ploidy: PloidyPolicy,
    /// Partially-missing call handling.
    pub half_call: HalfCallPolicy,
}

impl Default for VcfDecodeOptions {
    fn default() -> Self {
        Self {
            hard_calls: HardCallRule::file(SourceField::Gt),
            multiallelic: MultiallelicPolicy::default(),
            symbolic_alt: SymbolicAltPolicy::default(),
            unknown_contig: UnknownContigPolicy::default(),
            ploidy: PloidyPolicy::default(),
            half_call: HalfCallPolicy::default(),
        }
    }
}

impl VcfDecodeOptions {
    /// Reject option sets that cannot describe a coherent decode: a hard-call
    /// rule that reads no VCF `FORMAT` field, or reads one by a rule that field
    /// cannot supply.
    pub fn validate(&self) -> Result<(), String> {
        FieldReader::new(self.hard_calls).map(|_| ())
    }

    /// A stable digest of every field that changes decoded output, with the
    /// hard-call rule entering as `hard_calls`, the choice it is resolved from.
    ///
    /// The choice and not the resolved rule, because the field a choice reads
    /// is a function of the shard's header, which the sidecar's byte
    /// fingerprint already pins: a warm run can then compute this without
    /// reading a header. No choice digests as `file`, the only rule a run
    /// without one proceeds under.
    ///
    /// Deliberately hand-rolled FNV-1a over a canonical string rather than
    /// `DefaultHasher`, whose output is explicitly not stable across Rust
    /// releases. A sidecar written by one build must be rejected — or accepted —
    /// identically by the next.
    pub fn policy_fingerprint(&self, hard_calls: Option<HardCallChoice>) -> String {
        let canonical = format!(
            "hard_calls={};multi={:?};symbolic={:?};contig={:?};ploidy={:?};half={:?}",
            hard_calls
                .unwrap_or(HardCallChoice::File)
                .fingerprint_fragment(),
            self.multiallelic,
            self.symbolic_alt,
            self.unknown_contig,
            self.ploidy,
            self.half_call
        );
        format!("{:016x}", fnv1a64(canonical.as_bytes()))
    }
}

/// What a shard's header declares about the `FORMAT` fields a hard-call rule
/// can read, which is all a rule is resolved from.
///
/// Persisted in the row-anchor sidecar, so a warm run resolves the rule without
/// reading a header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DeclaredFields {
    gt: bool,
    gp: bool,
    /// How a declared `FORMAT/DS` is laid out; `None` when it is undeclared.
    ds: Option<DsLayout>,
}

/// The layout a `FORMAT/DS` declaration's `Number=` implies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum DsLayout {
    /// `A`, a fixed count, or `.`: one value per ALT, which the per-record
    /// count check confirms.
    PerAlt,
    /// `R`: REF first, so indexing it per ALT reads the REF dosage as the ALT
    /// dosage and inverts every call.
    ReferenceFirst,
    /// Anything else: per genotype, per ploidy, or local-allele indirection.
    Other,
}

impl DsLayout {
    /// Deliberately exhaustive with no wildcard arm: noodles' `Number` is not
    /// `#[non_exhaustive]`, so a new cardinality must fail to compile here
    /// rather than be read as one value per ALT.
    fn of(number: Number) -> Self {
        match number {
            Number::Count(_) | Number::AlternateBases | Number::Unknown => Self::PerAlt,
            Number::ReferenceAlternateBases => Self::ReferenceFirst,
            Number::Samples
            | Number::LocalAlternateBases
            | Number::LocalReferenceAlternateBases
            | Number::LocalSamples
            | Number::Ploidy
            | Number::BaseModifications => Self::Other,
        }
    }
}

impl DeclaredFields {
    pub(crate) fn of(header: &Header) -> Self {
        let formats = header.formats();
        Self {
            gt: formats.contains_key("GT"),
            gp: formats.contains_key("GP"),
            ds: formats.get("DS").map(|ds| DsLayout::of(ds.number())),
        }
    }

    /// Resolve `choice` against these declarations. `input` names the shard in
    /// a refusal.
    ///
    /// With no choice, a header declaring `DS` or `GP` is refused with the
    /// rules it can supply, and any other header reads `GT`.
    pub(crate) fn hard_calls(
        &self,
        input: &str,
        choice: Option<HardCallChoice>,
    ) -> Result<HardCallRule, HardCallRuleError> {
        resolve_hard_call_rule(input, self.evidence().as_ref(), &self.support(), choice)
    }

    fn evidence(&self) -> Option<DosageEvidence> {
        match (self.ds.is_some(), self.gp) {
            (true, true) => Some(DosageEvidence::new("genotype dosages and probabilities")),
            (true, false) => Some(DosageEvidence::new("genotype dosages")),
            (false, true) => Some(DosageEvidence::new("genotype probabilities")),
            (false, false) => None,
        }
    }

    /// `GT` is reserved by the VCF specification, so a header that declares
    /// neither `DS` nor `GP` still offers `file` without declaring `GT`; each
    /// record is checked to carry it.
    fn support(&self) -> RuleSupport {
        RuleSupport {
            file: if self.gt || self.evidence().is_none() {
                Ok(SourceField::Gt)
            } else {
                Err("its header declares no FORMAT/GT")
            },
            probability: if self.gp {
                Ok(SourceField::Gp)
            } else {
                Err("its header declares no FORMAT/GP")
            },
            dosage: match (self.ds, self.gp) {
                (Some(DsLayout::PerAlt), _) => Ok(SourceField::Ds),
                (Some(DsLayout::ReferenceFirst), _) => Err(
                    "its header declares FORMAT/DS with Number=R, ordered REF first, so reading \
                     it per ALT would invert every call",
                ),
                (Some(DsLayout::Other), _) => Err(
                    "its header declares FORMAT/DS with a Number other than A, a fixed count or \
                     '.', so it is not one dosage per ALT",
                ),
                (None, true) => Ok(SourceField::Gp),
                (None, false) => Err("its header declares neither FORMAT/DS nor FORMAT/GP"),
            },
        }
    }
}

/// How a decoder reads its rule's field, fixed once when it is configured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum FieldReader {
    /// `file`: `GT` as written.
    Gt,
    /// `dosage` from `DS`.
    Ds(DosageWindows),
    /// `probability` from `GP`.
    Gp { min_probability: f32 },
    /// `dosage` as the expected ALT count under `GP`.
    ExpectedFromGp(DosageWindows),
}

impl FieldReader {
    pub(crate) fn new(rule: HardCallRule) -> Result<Self, String> {
        let field = rule.read_field(VCF_INPUT).map_err(|e| e.to_string())?;
        match (field, rule.choice()) {
            (SourceField::Gt, HardCallChoice::File) => Ok(Self::Gt),
            (
                SourceField::Ds,
                HardCallChoice::Dosage {
                    max_dosage_distance,
                },
            ) => Ok(Self::Ds(DosageWindows::new(max_dosage_distance))),
            (SourceField::Gp, HardCallChoice::Probability { min_probability }) => {
                Ok(Self::Gp { min_probability })
            }
            (
                SourceField::Gp,
                HardCallChoice::Dosage {
                    max_dosage_distance,
                },
            ) => Ok(Self::ExpectedFromGp(DosageWindows::new(
                max_dosage_distance,
            ))),
            _ => Err(format!(
                "hard-call rule {rule} is not one a VCF decoder applies"
            )),
        }
    }

    /// The `FORMAT` key this reader reads.
    pub(crate) fn key(self) -> &'static str {
        match self {
            Self::Gt => "GT",
            Self::Ds(_) => "DS",
            Self::Gp { .. } | Self::ExpectedFromGp(_) => "GP",
        }
    }
}

/// FNV-1a, hand-rolled so the digest is stable across Rust releases.
///
/// Lives in `empiroar-genotype-io` because the sidecar machinery names a
/// fallback cache file by a digest of the shard URI and needs the same
/// stability guarantee; used here for the decode-policy digest that the
/// fingerprint carries.
pub(crate) use empiroar_genotype_io::sidecar::fnv1a64;

/// Why an ALT allele present in the record produced no ROAR row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason {
    /// Dropped by [`MultiallelicPolicy::FirstAltOnly`].
    NotFirstAlt,
    /// Dropped by [`SymbolicAltPolicy::Skip`].
    SymbolicAlt,
    /// Dropped by [`UnknownContigPolicy::Skip`]: the whole record's `CHROM` is
    /// not a chromosome ROAR can partition on.
    UnknownContig,
}

/// One ALT the record carried but that will not become a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkippedAlt {
    /// Zero-based index into the record's `ALT` column.
    pub alt_index: usize,
    /// Why it was dropped.
    pub reason: SkipReason,
}

/// Which of a record's ALTs become rows, in emission order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitPlan {
    /// Zero-based ALT indices to emit, ascending.
    pub emitted: Vec<usize>,
    /// ALTs deliberately dropped, for the conversion report.
    pub skipped: Vec<SkippedAlt>,
}

impl SplitPlan {
    /// Number of ROAR rows this record contributes.
    pub fn emitted_rows(&self) -> usize {
        self.emitted.len()
    }
}

/// Decides how many rows a record yields, and which ALT each row carries.
///
/// # Why this must stay a pure function of the record
///
/// [`Self::emitted_rows`] is what the persisted row-anchor sidecar counts in.
/// Chromosome-local ROAR ordinals are **not** VCF line ordinals precisely
/// because of the split, so if this function ever consults anything but the
/// record and its own fixed options — a global counter, a cache, the position
/// in the file — every persisted anchor silently points at the wrong variant
/// and the resulting dataset is corrupt with no error anywhere.
#[derive(Debug, Clone, Default)]
pub struct MultiallelicSplitter {
    multiallelic: MultiallelicPolicy,
    symbolic_alt: SymbolicAltPolicy,
    unknown_contig: UnknownContigPolicy,
}

impl MultiallelicSplitter {
    /// Build a splitter from the record-shaping half of the decode options.
    pub fn new(options: &VcfDecodeOptions) -> Self {
        Self {
            multiallelic: options.multiallelic,
            symbolic_alt: options.symbolic_alt,
            unknown_contig: options.unknown_contig,
        }
    }

    /// Resolve a record's ALTs into rows.
    pub fn plan(&self, record: &RecordBuf) -> Result<SplitPlan, DecodeError> {
        let alts: &[String] = record.alternate_bases().as_ref();

        // Checked before anything else about the record: if the contig is being
        // dropped, nothing downstream of it can matter, and a malformed ALT on a
        // decoy contig must not abort a run that was told to skip decoys.
        let contig = record.reference_sequence_name();
        if chromosome::canonical(contig).is_none() {
            match self.unknown_contig {
                UnknownContigPolicy::Error => {
                    return Err(DecodeError::record(DecodeErrorKind::UnknownContig {
                        contig: contig.to_string(),
                    }));
                }
                UnknownContigPolicy::Skip => {
                    return Ok(SplitPlan {
                        emitted: Vec::new(),
                        skipped: (0..alts.len())
                            .map(|alt_index| SkippedAlt {
                                alt_index,
                                reason: SkipReason::UnknownContig,
                            })
                            .collect(),
                    });
                }
            }
        }

        if alts.is_empty() {
            return Err(DecodeError::record(DecodeErrorKind::NoAlternateAllele));
        }
        if alts.len() > 1 && self.multiallelic == MultiallelicPolicy::Error {
            return Err(DecodeError::record(DecodeErrorKind::MultiallelicRefused {
                alt_count: alts.len(),
            }));
        }

        let considered = match self.multiallelic {
            MultiallelicPolicy::FirstAltOnly => 1,
            MultiallelicPolicy::SplitToBiallelic | MultiallelicPolicy::Error => alts.len(),
        };

        let mut emitted = Vec::with_capacity(considered);
        let mut skipped = Vec::new();
        for (alt_index, alt) in alts.iter().enumerate() {
            if alt_index >= considered {
                skipped.push(SkippedAlt {
                    alt_index,
                    reason: SkipReason::NotFirstAlt,
                });
                continue;
            }
            if !is_literal_bases(alt) {
                match self.symbolic_alt {
                    SymbolicAltPolicy::Error => {
                        return Err(DecodeError::record(DecodeErrorKind::SymbolicAlt {
                            alt_index,
                            allele: alt.clone(),
                        }));
                    }
                    SymbolicAltPolicy::Skip => {
                        skipped.push(SkippedAlt {
                            alt_index,
                            reason: SkipReason::SymbolicAlt,
                        });
                        continue;
                    }
                }
            }
            emitted.push(alt_index);
        }
        Ok(SplitPlan { emitted, skipped })
    }

    /// Number of ROAR rows this record yields. See the type-level warning.
    pub fn emitted_rows(&self, record: &RecordBuf) -> Result<usize, DecodeError> {
        Ok(self.plan(record)?.emitted_rows())
    }
}

/// Turns one VCF record and one ALT index into ROAR bitmaps.
#[derive(Debug, Clone)]
pub struct VcfGenotypeDecoder {
    options: VcfDecodeOptions,
    reader: FieldReader,
}

impl Default for VcfGenotypeDecoder {
    fn default() -> Self {
        Self {
            options: VcfDecodeOptions::default(),
            reader: FieldReader::Gt,
        }
    }
}

impl VcfGenotypeDecoder {
    /// Build a decoder, rejecting a rule it cannot apply up front.
    pub fn new(options: VcfDecodeOptions) -> Result<Self, String> {
        let reader = FieldReader::new(options.hard_calls)?;
        Ok(Self { options, reader })
    }

    /// The options this decoder was built with.
    pub fn options(&self) -> &VcfDecodeOptions {
        &self.options
    }

    /// A splitter agreeing with this decoder's record-shaping policy.
    pub fn splitter(&self) -> MultiallelicSplitter {
        MultiallelicSplitter::new(&self.options)
    }

    /// Fill `out` with the calls for `alt_index`, read from the rule's field.
    ///
    /// `out` is fully overwritten, including its orientation flags, so a caller
    /// may reuse one allocation across rows.
    pub fn decode(
        &self,
        record: &RecordBuf,
        header: &Header,
        alt_index: usize,
        out: &mut ETXRoaringGenotype,
    ) -> Result<(), DecodeError> {
        let alt_count = record.alternate_bases().as_ref().len();
        if alt_index >= alt_count {
            return Err(DecodeError::record(DecodeErrorKind::AltIndexOutOfRange {
                alt_index,
                alt_count,
            }));
        }

        // Sample columns are positional against the header's sample list. A
        // record with a different count is not something to guess at: every
        // bitmap index would be shifted, so every genotype in the row would be
        // attributed to the wrong person.
        let expected_samples = header.sample_names().len();
        let actual_samples = record.samples().values().count();
        if actual_samples != expected_samples {
            return Err(DecodeError::record(DecodeErrorKind::SampleCountMismatch {
                expected: expected_samples,
                actual: actual_samples,
            }));
        }

        out.hets = Bitmap::new();
        out.encoded_homs = Bitmap::new();
        out.missings = Bitmap::new();
        // VCF REF/ALT are definitional, so the row is already in its final
        // orientation — unlike PLINK's A1/A2, which `--reference` may overturn.
        out.set_orientation(VariantOrientation::ALT_ENCODED);

        let key = self.reader.key();
        // The index pass refuses a record without the field before anything is
        // written; this guards a reader handed an index it did not build.
        let series = record.samples().select(key).ok_or_else(|| {
            DecodeError::record(DecodeErrorKind::NoUsableField {
                wanted: key,
                present: record.samples().keys().as_ref().iter().cloned().collect(),
            })
        })?;

        // One `match` per row, not per sample: each arm is its own loop.
        match self.reader {
            FieldReader::Gt => fill_calls(out, expected_samples, |sample| {
                self.call_from_gt(&series, sample, alt_index, alt_count)
            }),
            FieldReader::Ds(windows) => {
                let gt = record.samples().select("GT");
                fill_calls(out, expected_samples, |sample| {
                    self.call_from_ds(&series, gt.as_ref(), sample, alt_index, alt_count, &windows)
                })
            }
            FieldReader::Gp { min_probability } => {
                let mut probabilities = Vec::new();
                fill_calls(out, expected_samples, |sample| {
                    self.call_from_gp(
                        &series,
                        sample,
                        alt_index,
                        alt_count,
                        min_probability,
                        &mut probabilities,
                    )
                })
            }
            FieldReader::ExpectedFromGp(windows) => {
                let copies = AltCopyTables::new(alt_count, alt_index);
                let mut probabilities = Vec::new();
                fill_calls(out, expected_samples, |sample| {
                    self.expected_from_gp(
                        &series,
                        sample,
                        alt_count,
                        &copies,
                        &windows,
                        &mut probabilities,
                    )
                })
            }
        }
    }
}

/// Add each sample's call to the bitmaps it belongs in.
#[inline]
fn fill_calls(
    out: &mut ETXRoaringGenotype,
    samples: usize,
    mut call: impl FnMut(usize) -> Result<Call, DecodeError>,
) -> Result<(), DecodeError> {
    for sample_index in 0..samples {
        let index = sample_index as u32;
        match call(sample_index)? {
            Call::HomRef => {}
            Call::Het => out.hets.add(index),
            Call::HomAlt => out.encoded_homs.add(index),
            Call::Missing => out.missings.add(index),
        }
    }
    Ok(())
}

/// Copies of one row's target ALT in each `GP` genotype, for both ploidies a
/// `GP` length can imply. Built once per row, never per sample.
struct AltCopyTables {
    haploid: Vec<u8>,
    diploid: Vec<u8>,
}

impl AltCopyTables {
    fn new(alt_count: usize, alt_index: usize) -> Self {
        let allele_count = alt_count + 1;
        let target = alt_index + 1;
        let genotypes = diploid_genotype_count(allele_count).unwrap_or(0);
        Self {
            haploid: (0..allele_count).map(|a| u8::from(a == target)).collect(),
            diploid: (0..genotypes)
                .map(|index| {
                    let (a, b) = diploid_genotype_alleles(index);
                    u8::from(a == target) + u8::from(b == target)
                })
                .collect(),
        }
    }

    fn for_ploidy(&self, ploidy: usize) -> &[u8] {
        if ploidy == 1 {
            &self.haploid
        } else {
            &self.diploid
        }
    }
}

/// One sample's resolved call for one ALT.
///
/// An alias, not a type: the states are ROAR's, not VCF's, and every format's
/// decoder resolves to the same four. Aliased rather than imported under its own
/// name so the `Call::HomRef` spelling the decode branches below use reads as
/// what it is — this module's local vocabulary for a shared type.
use empiroar_core::genotype_calling::HardCall as Call;

impl VcfGenotypeDecoder {
    /// `GT` → call, folding every non-target ALT into REF.
    fn call_from_gt(
        &self,
        series: &Series<'_>,
        sample_index: usize,
        alt_index: usize,
        alt_count: usize,
    ) -> Result<Call, DecodeError> {
        // A `.` value, or a trailing FORMAT field the writer omitted entirely,
        // is a no-call rather than an error: the spec permits both.
        let Some(Some(value)) = series.get(sample_index) else {
            return Ok(Call::Missing);
        };
        let Value::Genotype(genotype) = value else {
            return Err(DecodeError::sample(
                sample_index,
                DecodeErrorKind::UnexpectedValueType {
                    key: "GT".to_string(),
                    found: value_type_name(value),
                    wanted: "genotype",
                },
            ));
        };

        let alleles = genotype.as_ref();
        let ploidy = alleles.len();
        if ploidy == 0 {
            return Ok(Call::Missing);
        }
        // The target ALT's allele position in the record's own numbering: 0 is
        // REF, so ALT `k` (zero-based) is position `k + 1`.
        let target_position = alt_index + 1;

        let mut alt_copies = 0usize;
        let mut ref_copies = 0usize;
        let mut missing_copies = 0usize;
        for allele in alleles {
            match allele.position() {
                None => missing_copies += 1,
                Some(p) if p == target_position => alt_copies += 1,
                // Both REF and a *different* ALT count as reference here: that
                // is exactly `bcftools norm -m-any`, and it is forced anyway
                // because the row has one ALT slot.
                Some(p) if p <= alt_count => ref_copies += 1,
                // Beyond the record's own ALT list, `GT` has no meaning at all:
                // VCF 4.3 s1.6.2 defines allele values only up to the number of
                // ALTs present. Folding it into REF -- which is what the arm
                // above would otherwise do -- turns a hand-edited or
                // ALT-rewritten file into a cohort of confident hom-refs with
                // nothing anywhere to show it happened.
                Some(p) => {
                    return Err(DecodeError::sample(
                        sample_index,
                        DecodeErrorKind::GtAlleleOutOfRange {
                            position: p,
                            alt_count,
                        },
                    ))
                }
            }
        }

        if missing_copies > 0 {
            if missing_copies == ploidy {
                return Ok(Call::Missing);
            }
            match self.options.half_call {
                HalfCallPolicy::Missing => return Ok(Call::Missing),
                HalfCallPolicy::Reference => ref_copies += missing_copies,
                HalfCallPolicy::Error => {
                    return Err(DecodeError::sample(
                        sample_index,
                        DecodeErrorKind::HalfCall { ploidy },
                    ))
                }
            }
        }

        debug_assert_eq!(alt_copies + ref_copies, ploidy);
        match self.options.ploidy {
            PloidyPolicy::DiploidOnly if ploidy != 2 => Err(DecodeError::sample(
                sample_index,
                DecodeErrorKind::UnsupportedPloidy { ploidy },
            )),
            PloidyPolicy::HaploidAsMissing if ploidy == 1 => Ok(Call::Missing),
            _ => Ok(collapse_by_alt_count(alt_copies, ploidy)),
        }
    }

    /// `GP` → call, by floored argmax over the record's genotype posteriors.
    ///
    /// `GP` is `Number=G`, so a multiallelic record carries a posterior for
    /// every unordered genotype, not three. The argmax is taken over **all** of
    /// them and then mapped: a winner over alleles `{0, k}` becomes hom-ref,
    /// het, or hom-alt for the row of ALT `k`; a winner involving any other
    /// ALT becomes **missing**, because folding a confident ALT-2 call into
    /// hom-ref on the ALT-1 row would assert something the data denies.
    fn call_from_gp(
        &self,
        series: &Series<'_>,
        sample_index: usize,
        alt_index: usize,
        alt_count: usize,
        min_probability: f32,
        probabilities: &mut Vec<Option<f32>>,
    ) -> Result<Call, DecodeError> {
        let Some(ploidy) = self.read_gp(series, sample_index, alt_count, probabilities)? else {
            return Ok(Call::Missing);
        };

        // The floor and the phred-scale guard both live in the kernel: catching a
        // VCFv4.2 phred-scaled `GP` before it is read as a probability matters
        // here for the same reason it matters for a mis-scaled BGEN block, and a
        // second copy of the check is a second thing to forget to fix.
        let best_index = floored_argmax(probabilities, min_probability, GP_VALUE_TOLERANCE)
            .map_err(|bad| {
                DecodeError::sample(
                    sample_index,
                    DecodeErrorKind::GpNotProbability { value: bad.value },
                )
            })?;
        // `None` covers both "every posterior was absent" and "the winner did
        // not clear the floor". Neither says anything about the genotype, and
        // this path reported the same `Missing` for both before the kernel
        // existed.
        let Some(best_index) = best_index else {
            return Ok(Call::Missing);
        };
        if ploidy == 1 && self.options.ploidy == PloidyPolicy::HaploidAsMissing {
            return Ok(Call::Missing);
        }

        let target_position = alt_index + 1;
        // A fixed-size pair rather than a `Vec`: this runs once per sample per
        // variant, and the diploid case never has more than two alleles.
        let alleles: &[usize] = if ploidy == 1 {
            &[best_index]
        } else {
            let (a, b) = diploid_genotype_alleles(best_index);
            &[a, b]
        };
        // A winning genotype that uses a *different* ALT is not this row's
        // business, and is not hom-ref either.
        if alleles.iter().any(|a| *a != 0 && *a != target_position) {
            return Ok(Call::Missing);
        }
        let alt_copies = alleles.iter().filter(|a| **a == target_position).count();
        Ok(collapse_by_alt_count(alt_copies, ploidy))
    }

    /// `GP` → call, by the expected ALT dosage under the posteriors.
    ///
    /// The dosage is the sum of each genotype's posterior times its copies of
    /// this row's ALT, so a genotype carrying another ALT contributes nothing,
    /// as `DS` does for a split row. It is rescaled onto `0..=2` by
    /// `2 / ploidy`. A vector with any absent value has no expected dosage and
    /// is missing.
    fn expected_from_gp(
        &self,
        series: &Series<'_>,
        sample_index: usize,
        alt_count: usize,
        copies: &AltCopyTables,
        windows: &DosageWindows,
        probabilities: &mut Vec<Option<f32>>,
    ) -> Result<Call, DecodeError> {
        let Some(ploidy) = self.read_gp(series, sample_index, alt_count, probabilities)? else {
            return Ok(Call::Missing);
        };
        let mut absent = false;
        for probability in probabilities.iter() {
            match probability {
                None => absent = true,
                Some(p) if !p.is_finite() || *p < 0.0 || *p > 1.0 + GP_VALUE_TOLERANCE => {
                    return Err(DecodeError::sample(
                        sample_index,
                        DecodeErrorKind::GpNotProbability { value: *p },
                    ));
                }
                Some(_) => {}
            }
        }
        if absent || (ploidy == 1 && self.options.ploidy == PloidyPolicy::HaploidAsMissing) {
            return Ok(Call::Missing);
        }
        let dosage = expected_alt_copies(probabilities, copies.for_ploidy(ploidy));
        Ok(nearest_dosage(dosage * 2.0 / ploidy as f32, windows))
    }

    /// One sample's `GP` into `probabilities`, returning the ploidy its length
    /// implies, or `None` when the value is absent.
    fn read_gp(
        &self,
        series: &Series<'_>,
        sample_index: usize,
        alt_count: usize,
        probabilities: &mut Vec<Option<f32>>,
    ) -> Result<Option<usize>, DecodeError> {
        let Some(Some(value)) = series.get(sample_index) else {
            return Ok(None);
        };
        numeric_array(value, "GP", sample_index, probabilities)?;
        let allele_count = alt_count + 1;

        // Length alone tells us the ploidy the writer assumed, because
        // `Number=G` is a function of ploidy and allele count.
        // Checked arithmetic via the kernel: a wrapped length compared against a
        // real one is how a cardinality check comes to pass on data it should
        // refuse. `alt_count` is bounded by the record, so the `None` arm is
        // unreachable in practice and reported as the length mismatch it is.
        let diploid_len = diploid_genotype_count(allele_count).unwrap_or(usize::MAX);
        let ploidy = if probabilities.len() == diploid_len {
            2
        } else if probabilities.len() == allele_count {
            1
        } else {
            return Err(DecodeError::sample(
                sample_index,
                DecodeErrorKind::GpLength {
                    found: probabilities.len(),
                    haploid: allele_count,
                    diploid: diploid_len,
                },
            ));
        };
        if ploidy == 1 && self.options.ploidy == PloidyPolicy::DiploidOnly {
            return Err(DecodeError::sample(
                sample_index,
                DecodeErrorKind::UnsupportedPloidy { ploidy },
            ));
        }
        Ok(Some(ploidy))
    }
}

impl VcfGenotypeDecoder {
    /// `DS` → call: the nearest whole genotype within the rule's distance, on
    /// the `0..=2` scale.
    ///
    /// `DS` counts ALT copies at the sample's own ploidy, taken from its `GT`
    /// when the record carries one and diploid otherwise, so it is rescaled by
    /// `2 / ploidy`: a haploid `DS` of 1.0 is one copy of one, hom-alt.
    ///
    /// A value outside `[0, 2]`, or a NaN, is **missing** rather than an error —
    /// the documented policy, and the one place in this module where impossible
    /// data does not abort.
    fn call_from_ds(
        &self,
        series: &Series<'_>,
        gt: Option<&Series<'_>>,
        sample_index: usize,
        alt_index: usize,
        alt_count: usize,
        windows: &DosageWindows,
    ) -> Result<Call, DecodeError> {
        let Some(Some(value)) = series.get(sample_index) else {
            return Ok(Call::Missing);
        };
        // `DS` is `Number=A`: exactly one value per ALT, so a split row reads its
        // own component and a scalar is valid only where there is one ALT.
        //
        // The count is checked in both directions, and that is the whole point.
        // Too few components was always caught downstream; too *many* was not,
        // and it is the dangerous direction, because the commonest cause is a
        // `Number=R` DS -- ordered REF, ALT1, ... -- being indexed as though it
        // were `Number=A`. That reads the REF dosage as the ALT dosage, so a
        // hom-ref sample is stored hom-alt: every call in the file inverted,
        // silently. Refusing any cardinality that is not "one per ALT" is the
        // only defence, since the two layouts are indistinguishable per value.
        let components = numeric_component_count(value, "DS", sample_index)?;
        if components != alt_count {
            return Err(DecodeError::sample(
                sample_index,
                DecodeErrorKind::DsCardinality {
                    found: components,
                    alt_count,
                },
            ));
        }
        let Some(dosage) = numeric_component(value, alt_index, "DS", sample_index)? else {
            return Ok(Call::Missing);
        };
        let ploidy = gt.map_or(2, |gt| gt_ploidy(gt, sample_index));
        match self.options.ploidy {
            PloidyPolicy::DiploidOnly if ploidy != 2 => Err(DecodeError::sample(
                sample_index,
                DecodeErrorKind::UnsupportedPloidy { ploidy },
            )),
            PloidyPolicy::HaploidAsMissing if ploidy == 1 => Ok(Call::Missing),
            _ => Ok(nearest_dosage(dosage * 2.0 / ploidy as f32, windows)),
        }
    }
}

/// The allele count of one sample's `GT`, or diploid when it has none.
fn gt_ploidy(gt: &Series<'_>, sample_index: usize) -> usize {
    match gt.get(sample_index) {
        Some(Some(Value::Genotype(genotype))) if !genotype.as_ref().is_empty() => {
            genotype.as_ref().len()
        }
        _ => 2,
    }
}

/// How many components a numeric `FORMAT` value carries: 1 for a scalar.
///
/// Counts positions, not present values — an explicit `.` inside an array still
/// occupies its component, so `0.9,.` at a 2-ALT site is correctly cardinal 2.
fn numeric_component_count(
    value: &Value,
    key: &str,
    sample_index: usize,
) -> Result<usize, DecodeError> {
    match value {
        Value::Float(_) | Value::Integer(_) | Value::String(_) => Ok(1),
        Value::Array(Array::Float(values)) => Ok(values.len()),
        Value::Array(Array::Integer(values)) => Ok(values.len()),
        Value::Array(Array::String(values)) => Ok(values.len()),
        other => Err(DecodeError::sample(
            sample_index,
            DecodeErrorKind::UnexpectedValueType {
                key: key.to_string(),
                found: value_type_name(other),
                wanted: "number",
            },
        )),
    }
}

/// One component of a possibly-scalar, possibly-array numeric `FORMAT` value.
///
/// `Ok(None)` is an explicit `.` in that position.
fn numeric_component(
    value: &Value,
    index: usize,
    key: &str,
    sample_index: usize,
) -> Result<Option<f32>, DecodeError> {
    match value {
        Value::Float(v) => scalar_component(Some(*v), index, key, sample_index),
        Value::Integer(v) => scalar_component(Some(*v as f32), index, key, sample_index),
        // A writer that declared the field `Type=String` still wrote a number;
        // failing the run over a header typo is worse than parsing it. A value
        // that is genuinely not a number still aborts, below.
        Value::String(s) => {
            let parsed = parse_numeric(s, key, sample_index)?;
            scalar_component(parsed, index, key, sample_index)
        }
        Value::Array(array) => array_component(array, index, key, sample_index),
        other => Err(DecodeError::sample(
            sample_index,
            DecodeErrorKind::UnexpectedValueType {
                key: key.to_string(),
                found: value_type_name(other),
                wanted: "number",
            },
        )),
    }
}

fn scalar_component(
    value: Option<f32>,
    index: usize,
    key: &str,
    sample_index: usize,
) -> Result<Option<f32>, DecodeError> {
    if index == 0 {
        Ok(value)
    } else {
        // A multiallelic split row asked for component N of a field that only
        // carries one value. Guessing would attribute allele 1's dosage to
        // allele 2.
        Err(DecodeError::sample(
            sample_index,
            DecodeErrorKind::ComponentOutOfRange {
                key: key.to_string(),
                index,
                len: 1,
            },
        ))
    }
}

fn array_component(
    array: &Array,
    index: usize,
    key: &str,
    sample_index: usize,
) -> Result<Option<f32>, DecodeError> {
    let (len, value) = match array {
        Array::Float(values) => (values.len(), values.get(index).copied().flatten()),
        Array::Integer(values) => (
            values.len(),
            values.get(index).copied().flatten().map(|v| v as f32),
        ),
        Array::String(values) => {
            let raw = values.get(index).cloned().flatten();
            let parsed = match raw {
                Some(s) => parse_numeric(&s, key, sample_index)?,
                None => None,
            };
            (values.len(), parsed)
        }
        Array::Character(_) => {
            return Err(DecodeError::sample(
                sample_index,
                DecodeErrorKind::UnexpectedValueType {
                    key: key.to_string(),
                    found: "character array",
                    wanted: "number array",
                },
            ))
        }
    };
    if index >= len {
        return Err(DecodeError::sample(
            sample_index,
            DecodeErrorKind::ComponentOutOfRange {
                key: key.to_string(),
                index,
                len,
            },
        ));
    }
    Ok(value)
}

/// Every numeric `FORMAT` array component into `out`, with `None` for an
/// explicit `.`. `out` is cleared first, so one buffer serves every sample.
fn numeric_array(
    value: &Value,
    key: &str,
    sample_index: usize,
    out: &mut Vec<Option<f32>>,
) -> Result<(), DecodeError> {
    out.clear();
    match value {
        Value::Float(v) => out.push(Some(*v)),
        Value::Integer(v) => out.push(Some(*v as f32)),
        Value::String(s) => {
            // A `Type=String` GP arrives as one comma-joined token rather than
            // a parsed array, so split it back apart.
            for token in s.split(',') {
                out.push(parse_numeric(token, key, sample_index)?);
            }
        }
        Value::Array(Array::Float(values)) => out.extend_from_slice(values),
        Value::Array(Array::Integer(values)) => {
            out.extend(values.iter().map(|v| v.map(|v| v as f32)))
        }
        Value::Array(Array::String(values)) => {
            for value in values {
                out.push(match value {
                    Some(s) => parse_numeric(s, key, sample_index)?,
                    None => None,
                });
            }
        }
        other => {
            return Err(DecodeError::sample(
                sample_index,
                DecodeErrorKind::UnexpectedValueType {
                    key: key.to_string(),
                    found: value_type_name(other),
                    wanted: "number array",
                },
            ))
        }
    }
    Ok(())
}

fn parse_numeric(raw: &str, key: &str, sample_index: usize) -> Result<Option<f32>, DecodeError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Ok(None);
    }
    trimmed.parse::<f32>().map(Some).map_err(|_| {
        DecodeError::sample(
            sample_index,
            DecodeErrorKind::NotNumeric {
                key: key.to_string(),
                raw: trimmed.to_string(),
            },
        )
    })
}

fn value_type_name(value: &Value) -> &'static str {
    match value {
        Value::Integer(_) => "integer",
        Value::Float(_) => "float",
        Value::Character(_) => "character",
        Value::String(_) => "string",
        Value::Genotype(_) => "genotype",
        Value::Array(Array::Integer(_)) => "integer array",
        Value::Array(Array::Float(_)) => "float array",
        Value::Array(Array::Character(_)) => "character array",
        Value::Array(Array::String(_)) => "string array",
    }
}

/// A record this module refuses to decode.
///
/// Every variant aborts the run. Nothing here is tallied-and-skipped: only the
/// policies a user explicitly opts into ([`MultiallelicPolicy::FirstAltOnly`],
/// [`SymbolicAltPolicy::Skip`]) drop data, and those report it. The caller adds
/// the shard URI and the 1-based record number.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeError {
    sample_index: Option<usize>,
    kind: DecodeErrorKind,
}

impl DecodeError {
    fn record(kind: DecodeErrorKind) -> Self {
        Self {
            sample_index: None,
            kind,
        }
    }

    fn sample(sample_index: usize, kind: DecodeErrorKind) -> Self {
        Self {
            sample_index: Some(sample_index),
            kind,
        }
    }

    /// Zero-based sample column, when the failure was one sample's.
    pub fn sample_index(&self) -> Option<usize> {
        self.sample_index
    }

    /// What went wrong.
    pub fn kind(&self) -> &DecodeErrorKind {
        &self.kind
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.sample_index {
            Some(index) => write!(f, "sample column {}: {}", index + 1, self.kind),
            None => write!(f, "{}", self.kind),
        }
    }
}

impl error::Error for DecodeError {}

/// The specific reason a record could not be decoded.
#[derive(Debug, Clone, PartialEq)]
pub enum DecodeErrorKind {
    /// The record's `FORMAT` lacks the field the hard-call rule reads.
    NoUsableField {
        /// The key the rule reads.
        wanted: &'static str,
        /// Keys the record actually carried.
        present: Vec<String>,
    },
    /// The `ALT` column was empty, so there is no allele to store.
    NoAlternateAllele,
    /// More than one ALT under [`MultiallelicPolicy::Error`].
    MultiallelicRefused {
        /// How many ALTs the record carried.
        alt_count: usize,
    },
    /// An ALT that is not a literal base sequence, under
    /// [`SymbolicAltPolicy::Error`].
    SymbolicAlt {
        /// Zero-based index into the `ALT` column.
        alt_index: usize,
        /// The offending allele as written.
        allele: String,
    },
    /// A `CHROM` value ROAR cannot partition on, under
    /// [`UnknownContigPolicy::Error`].
    UnknownContig {
        /// The `CHROM` value as written.
        contig: String,
    },
    /// Internal: a row was requested for an ALT the record does not have.
    AltIndexOutOfRange {
        /// The requested zero-based ALT index.
        alt_index: usize,
        /// How many ALTs the record carried.
        alt_count: usize,
    },
    /// The record's sample columns do not match the header's sample list.
    SampleCountMismatch {
        /// Samples declared in the header.
        expected: usize,
        /// Sample columns on this record.
        actual: usize,
    },
    /// A `FORMAT` value was not of a usable type.
    UnexpectedValueType {
        /// The `FORMAT` key.
        key: String,
        /// What noodles parsed it as.
        found: &'static str,
        /// What this decoder needed.
        wanted: &'static str,
    },
    /// A value that should have been numeric was not.
    NotNumeric {
        /// The `FORMAT` key.
        key: String,
        /// The offending token.
        raw: String,
    },
    /// A split row needed component `index` of a field with only `len`.
    ComponentOutOfRange {
        /// The `FORMAT` key.
        key: String,
        /// The component the split row needed.
        index: usize,
        /// How many components the field carried.
        len: usize,
    },
    /// A partially-missing call under [`HalfCallPolicy::Error`].
    HalfCall {
        /// The call's ploidy.
        ploidy: usize,
    },
    /// A non-diploid call under [`PloidyPolicy::DiploidOnly`].
    UnsupportedPloidy {
        /// The call's ploidy.
        ploidy: usize,
    },
    /// `GP` had a length consistent with neither haploid nor diploid.
    GpLength {
        /// Values found.
        found: usize,
        /// Values a haploid record would carry.
        haploid: usize,
        /// Values a diploid record would carry.
        diploid: usize,
    },
    /// A `GP` value outside `[0, 1]`.
    GpNotProbability {
        /// The offending value.
        value: f32,
    },
    /// A `GT` allele index with no corresponding `ALT` allele.
    GtAlleleOutOfRange {
        /// The allele position as written: 0 is REF, 1 is the first ALT.
        position: usize,
        /// How many ALTs the record carried.
        alt_count: usize,
    },
    /// A `DS` field whose value count is not one per ALT.
    DsCardinality {
        /// Components the field carried.
        found: usize,
        /// ALTs the record carried, which is how many `Number=A` requires.
        alt_count: usize,
    },
}

impl fmt::Display for DecodeErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoUsableField { wanted, present } => write!(
                f,
                "FORMAT carries [{}] but not {wanted}, the field the hard-call rule \
                 reads. One run reads one field, so every record must carry it",
                present.join(", ")
            ),
            Self::NoAlternateAllele => {
                write!(f, "ALT is empty, so there is no alternate allele to store")
            }
            Self::MultiallelicRefused { alt_count } => write!(
                f,
                "{alt_count} ALT alleles, but multiallelic handling is set to 'error'. \
                 Use '--vcf-multiallelic split' to emit one row per ALT"
            ),
            Self::SymbolicAlt { alt_index, allele } => write!(
                f,
                "ALT {} is '{}', which is not a literal base sequence and cannot be \
                 stored in the ROAR 'alt' column. Use --vcf-symbolic-alt skip to drop \
                 such alleles, or pre-filter the input",
                alt_index + 1,
                allele
            ),
            Self::UnknownContig { contig } => write!(
                f,
                "CHROM '{contig}' is not a chromosome this format can partition on \
                 (recognised: 1-22, X, Y, M, with or without a 'chr' prefix). Use \
                 --vcf-unknown-contig skip to drop unplaced contigs, alt scaffolds \
                 and decoys, or pre-filter the input"
            ),
            Self::AltIndexOutOfRange {
                alt_index,
                alt_count,
            } => write!(
                f,
                "internal error: row requested for ALT index {alt_index} of a record \
                 with {alt_count} ALT alleles"
            ),
            Self::SampleCountMismatch { expected, actual } => write!(
                f,
                "{actual} sample columns, but the header declares {expected} samples; \
                 every genotype in this record would be attributed to the wrong sample"
            ),
            Self::UnexpectedValueType { key, found, wanted } => {
                write!(f, "{key} parsed as {found}, but a {wanted} was required")
            }
            Self::NotNumeric { key, raw } => {
                write!(f, "{key} value '{raw}' is not a number")
            }
            Self::ComponentOutOfRange { key, index, len } => write!(
                f,
                "{key} carries {len} value(s) but component {} was needed for this \
                 split row; the field is likely not Number=A",
                index + 1
            ),
            Self::HalfCall { ploidy } => write!(
                f,
                "partially-missing genotype at ploidy {ploidy}, and half-call handling \
                 is set to 'error'"
            ),
            Self::UnsupportedPloidy { ploidy } => write!(
                f,
                "ploidy {ploidy} call, but ploidy handling is set to 'diploid-only'"
            ),
            Self::GpLength {
                found,
                haploid,
                diploid,
            } => write!(
                f,
                "GP carries {found} values, which matches neither a haploid record \
                 ({haploid}) nor a diploid one ({diploid}) at this allele count"
            ),
            Self::GtAlleleOutOfRange {
                position,
                alt_count,
            } => write!(
                f,
                "GT names allele {position}, but the record has {alt_count} ALT \
                 allele(s), so the highest defined value is {alt_count} (0 is REF). \
                 The record is malformed -- most often ALT was rewritten without \
                 rewriting GT, or the line was truncated. Fix the input rather than \
                 letting the call be read as reference"
            ),
            Self::DsCardinality { found, alt_count } => write!(
                f,
                "DS carries {found} value(s) but the record has {alt_count} ALT \
                 allele(s); DS is Number=A, one value per ALT. If this is a \
                 Number=R (REF,ALT1,...) dosage, indexing it per-ALT would read the \
                 REF dosage as the ALT dosage and invert every call, so it is \
                 refused. Re-declare the field, or choose a --hard-calls rule that \
                 does not read DS"
            ),
            Self::GpNotProbability { value } => write!(
                f,
                "GP value {value} is outside [0, 1]. VCFv4.2 described GP as \
                 phred-scaled while VCFv4.3 defines it as a probability; this reader \
                 requires probabilities. Convert the field, or choose a --hard-calls \
                 rule that does not read GP"
            ),
        }
    }
}
