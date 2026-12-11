//! What a BGEN ingest did, in the numbers a user needs to trust the output.
//!
//! ROAR stores three bitmaps per variant and nothing else, so most of what this
//! crate decides is invisible in the dataset afterwards: which rule turned a
//! probability distribution into a call, how many calls the floor declined to
//! make, how many rows came from a phased source, how many ALTs a split
//! produced. None of it can be recovered from the parquet files. It is recorded
//! here so it lands beside `metadata.json` instead of being lost.
//!
//! # These are decode-time counters
//!
//! They count work *this run's* decode pass actually did. Under an
//! append-and-skip resume, windows already present in the dataset are never
//! decoded, so the counts describe the rows this run wrote and not the rows the
//! dataset holds.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use empiroar_core::hard_call_rule::HardCallRule;
use serde::{Deserialize, Serialize};

use crate::semantics::BgenDecodeOptions;

/// Where a cohort's sample identifiers came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SampleIdentitySource {
    /// The BGEN's own sample-identifier block.
    Embedded,
    /// A companion Oxford `.sample` file.
    ///
    /// The cross-shard sample **order is assumed, not verified**: shards without
    /// embedded identifiers carry nothing to compare against.
    SampleFile,
}

/// Live counters written during decode.
///
/// Every field is atomic because `next_batch` takes `&self` and rayon calls it
/// from many workers at once. `Relaxed` throughout: these are independent
/// counters read once at the end, with no ordering relationship to preserve.
#[derive(Debug, Default)]
pub struct BgenIngestTally {
    rows_unphased: AtomicU64,
    rows_phased: AtomicU64,
    calls_hom_ref: AtomicU64,
    calls_het: AtomicU64,
    calls_hom_alt: AtomicU64,
    calls_missing: AtomicU64,
    source_missing: AtomicU64,
    reference_checked: AtomicU64,
    reference_mismatched: AtomicU64,
    reference_unavailable: AtomicU64,
}

/// What comparing a row's REF against a reference genome established.
///
/// `Unavailable` is a distinct outcome rather than "not a mismatch" because the
/// two look identical in a two-way tally and mean opposite things. A FASTA whose
/// contigs are named `1..22` against a cohort on `chr1..chr22` answers *nothing*,
/// and "0 mismatches" would then be the most reassuring possible summary of a
/// reference that was never consulted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceOutcome {
    Matched,
    Mismatched,
    Unavailable,
}

impl BgenIngestTally {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one emitted row and whether its source block was phased.
    pub fn record_row(&self, phased: bool) {
        let counter = if phased {
            &self.rows_phased
        } else {
            &self.rows_unphased
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// Record the call classes one decoded row produced.
    ///
    /// Taken as a batch rather than per sample so the hot loop touches four
    /// atomics per variant instead of one per genotype.
    pub fn record_calls(&self, hom_ref: u64, het: u64, hom_alt: u64, missing: u64) {
        self.calls_hom_ref.fetch_add(hom_ref, Ordering::Relaxed);
        self.calls_het.fetch_add(het, Ordering::Relaxed);
        self.calls_hom_alt.fetch_add(hom_alt, Ordering::Relaxed);
        self.calls_missing.fetch_add(missing, Ordering::Relaxed);
    }

    /// Record samples the source itself flagged missing, as opposed to calls the
    /// rule declined to make.
    pub fn record_source_missing(&self, count: u64) {
        self.source_missing.fetch_add(count, Ordering::Relaxed);
    }

    pub fn record_reference_check(&self, outcome: ReferenceOutcome) {
        match outcome {
            ReferenceOutcome::Matched => {
                self.reference_checked.fetch_add(1, Ordering::Relaxed);
            }
            ReferenceOutcome::Mismatched => {
                self.reference_checked.fetch_add(1, Ordering::Relaxed);
                self.reference_mismatched.fetch_add(1, Ordering::Relaxed);
            }
            ReferenceOutcome::Unavailable => {
                self.reference_unavailable.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Freeze the counters into the report written beside `metadata.json`.
    pub fn snapshot(&self, context: ReportContext) -> BgenIngestReport {
        let rows_unphased = self.rows_unphased.load(Ordering::Relaxed);
        let rows_phased = self.rows_phased.load(Ordering::Relaxed);
        BgenIngestReport {
            bgen_spec_version: "bgen-1.2".to_string(),
            hard_calls: context.hard_calls,
            policy_digest: context.options.policy_fingerprint(),
            sample_identity: context.sample_identity,
            layouts: context.layouts,
            compressions: context.compressions,
            bit_depths: context.bit_depths,
            variants_scanned: context.variants_scanned,
            rows_emitted: rows_unphased + rows_phased,
            multiallelic_sites: context.multiallelic_sites,
            alts_skipped: context.alts_skipped,
            rows_unphased,
            rows_phased,
            calls_hom_ref: self.calls_hom_ref.load(Ordering::Relaxed),
            calls_het: self.calls_het.load(Ordering::Relaxed),
            calls_hom_alt: self.calls_hom_alt.load(Ordering::Relaxed),
            calls_missing: self.calls_missing.load(Ordering::Relaxed),
            source_missing: self.source_missing.load(Ordering::Relaxed),
            reference_checked: self.reference_checked.load(Ordering::Relaxed),
            reference_mismatched: self.reference_mismatched.load(Ordering::Relaxed),
            reference_unavailable: self.reference_unavailable.load(Ordering::Relaxed),
        }
    }
}

/// Plan-time facts the tally cannot know, folded in at snapshot time.
#[derive(Debug, Clone)]
pub struct ReportContext<'a> {
    pub options: &'a BgenDecodeOptions,
    pub hard_calls: HardCallRule,
    pub sample_identity: SampleIdentitySource,
    pub layouts: Vec<String>,
    pub compressions: Vec<String>,
    pub bit_depths: Vec<u8>,
    pub variants_scanned: u64,
    pub rows_emitted: u64,
    pub multiallelic_sites: u64,
    pub alts_skipped: u64,
}

/// A frozen [`BgenIngestTally`], written as `bgen_ingest_report.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BgenIngestReport {
    /// The specification revision this reader implements.
    pub bgen_spec_version: String,
    /// The rule that turned probabilities into calls.
    pub hard_calls: HardCallRule,
    /// The digest the sidecar fingerprint carries.
    pub policy_digest: String,
    pub sample_identity: SampleIdentitySource,
    /// Layouts seen across the cohort's shards.
    pub layouts: Vec<String>,
    /// Compression codecs seen across the cohort's shards.
    pub compressions: Vec<String>,
    /// Distinct probability bit depths seen.
    pub bit_depths: Vec<u8>,
    pub variants_scanned: u64,
    pub rows_emitted: u64,
    /// Sites with more than one ALT, each of which became several rows.
    pub multiallelic_sites: u64,
    /// ALTs dropped by an opted-into policy.
    pub alts_skipped: u64,
    pub rows_unphased: u64,
    pub rows_phased: u64,
    pub calls_hom_ref: u64,
    pub calls_het: u64,
    pub calls_hom_alt: u64,
    /// Calls that ended up missing, whether the source said so or the rule
    /// declined to call.
    pub calls_missing: u64,
    /// Of those, how many the source itself flagged.
    pub source_missing: u64,
    /// REF-vs-FASTA counters. `--from bgen` has no ingest decorator that
    /// records a reference check, so these stay zero. The fields remain so
    /// the JSON contract does not drop them.
    pub reference_checked: u64,
    pub reference_mismatched: u64,
    pub reference_unavailable: u64,
}

impl BgenIngestReport {
    /// Calls the rule declined to make, as opposed to ones the source omitted.
    ///
    /// Worth surfacing on its own: it is the number that moves when the floor
    /// changes, and a large value means the threshold is doing more than the
    /// caller probably intended.
    pub fn uncertain_calls(&self) -> u64 {
        self.calls_missing.saturating_sub(self.source_missing)
    }

    /// True when `reference_unavailable > 0` and nothing was checked.
    /// `--from bgen` never records a check, so this stays false there.
    pub fn reference_check_was_vacuous(&self) -> bool {
        self.reference_checked == 0 && self.reference_unavailable > 0
    }
}

impl fmt::Display for BgenIngestReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} row(s) decoded this run from {} variant(s) ({} unphased, {} phased); \
             calls: {} hom-ref, {} het, {} hom-alt, {} missing ({} of them uncertain rather \
             than absent from the source)",
            self.rows_emitted,
            self.variants_scanned,
            self.rows_unphased,
            self.rows_phased,
            self.calls_hom_ref,
            self.calls_het,
            self.calls_hom_alt,
            self.calls_missing,
            self.uncertain_calls(),
        )?;
        if self.reference_checked > 0 && self.reference_mismatched == 0 {
            write!(
                f,
                "; all {} row(s) checked agreed with the reference genome",
                self.reference_checked
            )?;
        } else if self.reference_checked > 0 {
            write!(
                f,
                "; {} of {} row(s) had a REF allele disagreeing with the reference genome \
                 (reported only, nothing was relabelled or dropped)",
                self.reference_mismatched, self.reference_checked
            )?;
        }
        Ok(())
    }
}
