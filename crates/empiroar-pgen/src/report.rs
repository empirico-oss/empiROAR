//! What a PGEN ingest did that the parquet output cannot show.
//!
//! A ROAR dataset records three bitmaps per variant and nothing about where
//! they came from. Which record encodings the source used, how many variants
//! were LD-compressed, whether the reference alleles were ever established —
//! none of it survives, and all of it is what someone asks about later when a
//! result looks wrong. So it is counted here and written beside the dataset.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use empiroar_core::hard_call_rule::HardCallRule;
use serde::{Deserialize, Serialize};

/// Live counters, shared with the source while the ingest runs.
///
/// Relaxed ordering throughout: these are tallies read once at the end, not
/// synchronisation between the workers that increment them.
#[derive(Debug, Default)]
pub struct PgenIngestTally {
    rows: AtomicU64,
    hom_ref: AtomicU64,
    het: AtomicU64,
    hom_alt: AtomicU64,
    missing: AtomicU64,
    raw_records: AtomicU64,
    one_bit_records: AtomicU64,
    difflist_records: AtomicU64,
    ld_records: AtomicU64,
    inverted_ld_records: AtomicU64,
    plink1_records: AtomicU64,
}

impl PgenIngestTally {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_calls(&self, hom_ref: u64, het: u64, hom_alt: u64, missing: u64) {
        self.hom_ref.fetch_add(hom_ref, Ordering::Relaxed);
        self.het.fetch_add(het, Ordering::Relaxed);
        self.hom_alt.fetch_add(hom_alt, Ordering::Relaxed);
        self.missing.fetch_add(missing, Ordering::Relaxed);
        self.rows.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_encoding(&self, encoding: crate::decode::MainTrackEncoding) {
        use crate::decode::MainTrackEncoding;
        use crate::MainTrack;
        let counter = match encoding {
            MainTrackEncoding::Plink1 => &self.plink1_records,
            MainTrackEncoding::Pgen(MainTrack::Raw) => &self.raw_records,
            MainTrackEncoding::Pgen(MainTrack::OneBit) => &self.one_bit_records,
            MainTrackEncoding::Pgen(MainTrack::DifflistOutside(_)) => &self.difflist_records,
            MainTrackEncoding::Pgen(MainTrack::LdDiff) => &self.ld_records,
            MainTrackEncoding::Pgen(MainTrack::LdDiffInverted) => &self.inverted_ld_records,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self, context: ReportContext) -> PgenIngestReport {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        PgenIngestReport {
            rows_emitted: load(&self.rows),
            hom_ref_calls: load(&self.hom_ref),
            het_calls: load(&self.het),
            hom_alt_calls: load(&self.hom_alt),
            missing_calls: load(&self.missing),
            raw_records: load(&self.raw_records),
            one_bit_records: load(&self.one_bit_records),
            difflist_records: load(&self.difflist_records),
            ld_records: load(&self.ld_records),
            inverted_ld_records: load(&self.inverted_ld_records),
            plink1_records: load(&self.plink1_records),
            storage_modes: context.storage_modes,
            shards: context.shards,
            reference_alleles_provisional: context.reference_alleles_provisional,
            hard_calls: context.hard_calls,
        }
    }
}

/// Facts about the run that the counters do not carry.
#[derive(Debug, Clone)]
pub struct ReportContext {
    pub storage_modes: Vec<String>,
    pub shards: usize,
    pub reference_alleles_provisional: bool,
    pub hard_calls: HardCallRule,
}

/// The `pgen_ingest_report.json` written beside `metadata.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PgenIngestReport {
    pub rows_emitted: u64,
    pub hom_ref_calls: u64,
    pub het_calls: u64,
    pub hom_alt_calls: u64,
    pub missing_calls: u64,
    pub raw_records: u64,
    pub one_bit_records: u64,
    pub difflist_records: u64,
    pub ld_records: u64,
    pub inverted_ld_records: u64,
    pub plink1_records: u64,
    pub storage_modes: Vec<String>,
    pub shards: usize,
    /// Whether any shard declared that none of its reference alleles are
    /// trusted, which is what a fileset converted from PLINK 1 looks like.
    pub reference_alleles_provisional: bool,
    /// How the calls were made, as `metadata.json` records it.
    pub hard_calls: HardCallRule,
}

impl fmt::Display for PgenIngestReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} row(s) from {} shard(s) [{}]; hard calls: {}; calls: {} hom-ref, {} het, {} \
             hom-alt, {} missing; records: {} raw, {} one-bit, {} difflist, {} LD, {} inverted \
             LD, {} PLINK 1",
            self.rows_emitted,
            self.shards,
            self.storage_modes.join(", "),
            self.hard_calls,
            self.hom_ref_calls,
            self.het_calls,
            self.hom_alt_calls,
            self.missing_calls,
            self.raw_records,
            self.one_bit_records,
            self.difflist_records,
            self.ld_records,
            self.inverted_ld_records,
            self.plink1_records,
        )
    }
}
