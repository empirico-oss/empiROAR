//! What a VCF ingest did, in the numbers a user needs to trust the output.
//!
//! ROAR stores three bitmaps per variant and nothing else, so several decisions
//! this crate makes are invisible in the dataset itself: how many ALTs a policy
//! dropped, how many REF alleles disagreed with the reference FASTA. None of
//! that can be recovered afterwards from the parquet files. It is recorded here
//! so it lands in the conversion report instead of being lost, beside the
//! hard-call rule every row was called by.
//!
//! # Why these are decode-time counters
//!
//! The tallies count work this run's decode pass actually did. Under an
//! append-and-skip resume, windows already present in the dataset are never
//! decoded, so the counts describe the rows *this run* wrote and not the rows the
//! dataset holds. That is the honest reading of them, and the summary text says
//! so rather than implying a whole-dataset audit.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use empiroar_core::hard_call_rule::HardCallRule;
use serde::{Deserialize, Serialize};

use crate::index::SkipTally;

/// Live counters written during decode.
///
/// Every field is atomic because `GenotypeBatchSource::next_batch` takes `&self`
/// and rayon calls it from many workers at once. `Relaxed` throughout: these are
/// independent counters read once at the end, with no ordering relationship
/// between them to preserve.
#[derive(Debug, Default)]
pub struct VcfIngestTally {
    rows: AtomicU64,
    reference_checked: AtomicU64,
    reference_mismatched: AtomicU64,
    reference_unavailable: AtomicU64,
}

/// What comparing one row's REF against a reference genome established.
///
/// [`Self::Unavailable`] is a distinct outcome rather than "not a mismatch"
/// because the two look identical in a two-way tally and mean opposite things. A
/// FASTA whose contigs are named `1..22` against a cohort on `chr1..chr22`
/// answers *nothing*, and a report saying "0 mismatches" would then be the most
/// reassuring possible summary of a reference that was never actually consulted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceOutcome {
    /// The reference agreed with the row's REF allele.
    Matched,
    /// The reference disagreed. Reported only — see [`VcfIngestReport`].
    Mismatched,
    /// The reference had no bases to offer at this position: an absent contig, a
    /// position past the contig's end, or a non-ACGTN byte in the span.
    Unavailable,
}

impl VcfIngestTally {
    /// A fresh set of counters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one decoded row.
    pub fn record_row(&self) {
        self.rows.fetch_add(1, Ordering::Relaxed);
    }

    /// Record the result of comparing one row's REF against a reference genome.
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

    /// Freeze the counters, beside the rule the rows were called by and the
    /// plan's skip tally.
    pub fn snapshot(&self, hard_calls: HardCallRule, skipped: SkipTally) -> VcfIngestReport {
        VcfIngestReport {
            hard_calls,
            rows: self.rows.load(Ordering::Relaxed),
            reference_checked: self.reference_checked.load(Ordering::Relaxed),
            reference_mismatched: self.reference_mismatched.load(Ordering::Relaxed),
            reference_unavailable: self.reference_unavailable.load(Ordering::Relaxed),
            skipped,
        }
    }
}

/// A frozen [`VcfIngestTally`], suitable for the conversion report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcfIngestReport {
    /// The rule every row was called by, and the `FORMAT` field it read.
    pub hard_calls: HardCallRule,
    /// Rows decoded this run.
    pub rows: u64,
    /// Rows whose REF was checked against a reference genome.
    pub reference_checked: u64,
    /// Of those, how many disagreed. Report-only: no row is dropped or relabelled.
    pub reference_mismatched: u64,
    /// Rows the reference genome could not answer for at all.
    ///
    /// Large here almost always means the FASTA's contig naming does not match the
    /// cohort's, so the check silently did nothing. See [`ReferenceOutcome`].
    pub reference_unavailable: u64,
    /// ALTs dropped by an opted-into policy, counted at plan time.
    pub skipped: SkipTally,
}

impl VcfIngestReport {
    /// Whether a requested reference check answered for nothing at all.
    ///
    /// The signature of a contig-naming mismatch, and worth calling out because
    /// its two-way summary — no rows checked, no mismatches — reads like success.
    pub fn reference_check_was_vacuous(&self) -> bool {
        self.reference_checked == 0 && self.reference_unavailable > 0
    }
}

impl fmt::Display for VcfIngestReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} row(s) decoded this run", self.rows)?;
        // Phrased as an affirmation when nothing disagreed. "0 of N rows
        // disagreed" is the same fact, but a reader scanning for trouble sees the
        // word "disagreeing" and stops on a run that was in fact clean.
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
        if self.reference_unavailable > 0 {
            write!(
                f,
                "; the reference genome had no bases at {} row(s){}",
                self.reference_unavailable,
                if self.reference_check_was_vacuous() {
                    " — it answered for none of them, which usually means its contig \
                     names do not match the cohort's"
                } else {
                    ""
                }
            )?;
        }
        if self.skipped.total() > 0 {
            write!(
                f,
                "; {} ALT(s) dropped by policy ({} beyond the first ALT, {} symbolic, \
                 {} on unrecognised contigs)",
                self.skipped.total(),
                self.skipped.not_first_alt,
                self.skipped.symbolic_alt,
                self.skipped.unknown_contig
            )?;
        }
        Ok(())
    }
}
