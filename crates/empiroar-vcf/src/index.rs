//! Ordinal-to-byte anchors: what makes a single-pass VCF randomly addressable.
//!
//! # The problem this solves
//!
//! [`GenotypeBatchSource::next_batch`] is stateless random access by
//! chromosome-local variant ordinal, called concurrently and out of order from a
//! rayon pool, and the writer derives its whole work plan from a row count it
//! must know before writing anything. A bgzf stream offers neither: it is
//! sequential, and its record count is nowhere in its bytes.
//!
//! [`ShardIndex`] is one sequential pass that records both — a row count per
//! chromosome, and a byte anchor every `stride` rows — after which the shard
//! answers ordinal queries like a `.bed` file does.
//!
//! # Why the ordinals are not line numbers
//!
//! A multiallelic site becomes one ROAR row per ALT, so a shard emits more rows
//! than it has lines, and the two counts diverge unpredictably part-way through
//! a file. Every count and every anchor here is in **emitted-row** space.
//! [`RowAnchor::alt_to_skip`] is what makes a site straddling an anchor boundary
//! resumable: it names how many of that record's own rows belong to the previous
//! batch.
//!
//! Get this wrong and nothing errors — `next_batch` returns the wrong variants
//! with the right shape, and the dataset is silently corrupt. That is why
//! [`MultiallelicSplitter::emitted_rows`] must be a pure function of the record,
//! and why [`ShardFingerprint`] covers the decode policy and not only the bytes.
//!
//! # The hard-call field check
//!
//! The pass also refuses any record that lacks the field the run's hard-call
//! rule reads, naming the record. It is the only check that runs before any
//! part file exists: a decode-time refusal would fire inside one chromosome's
//! worker after other chromosomes were written. A warm run is covered too,
//! because the fingerprint covers the hard-call choice, so a sidecar is reused
//! only under the choice whose pass already checked every record.
//!
//! # Why not tabix
//!
//! A `.tbi` seeded by `bcftools index` can supply the chromosome list and
//! position spans, and its `mapped_record_count` is an `Option` that counts
//! *lines*. It can never supply emitted-row counts, which is the one thing the
//! writer needs. Anchors are cheap enough that a second index format is not
//! worth carrying: at `stride = 1000`, 700M rows cost ~11 MB.
//!
//! [`GenotypeBatchSource::next_batch`]: empiroar_genotype_io::parquet_utils::GenotypeBatchSource::next_batch

use std::collections::HashMap;
use std::{error, fmt, io};

use empiroar_core::chromosome;
use empiroar_core::hard_call_rule::{HardCallChoice, HardCallRule, HardCallRuleError};
use empiroar_genotype_io::sidecar::{
    load_sidecar, log_sidecar_rejected, store_sidecar, SourceFingerprint,
};
use empiroar_storage::StorageBackend;
use log::debug;
use noodles::vcf::variant::RecordBuf;
use serde::{Deserialize, Serialize};

use crate::cursor::{detect_format, RecordCursor, ShardFormat};
use crate::semantics::{
    DeclaredFields, FieldReader, MultiallelicSplitter, SkipReason, VcfDecodeOptions,
};
use empiroar_storage::shard_reader::ShardHandle;

// Sidecar naming, the caching policy, and the fingerprint shape are
// format-blind and live in `empiroar-genotype-io`; see that module for why.
// Re-exported here because they are this crate's own vocabulary at every call
// site, and because `--vcf-index-cache` is spelled `empiroar_vcf::SidecarPolicy`
// by `args.rs` and by the generated pyo3 config.
pub use empiroar_genotype_io::sidecar::{
    sidecar_uri_for, working_dir_sidecar_for, SIDECAR_EXTENSION,
};

/// Which format wrote a sidecar, recorded inside it.
///
/// Every format shares [`SIDECAR_EXTENSION`], so this is what stops one crate
/// deserializing another's anchors into its own shape when a file has been
/// renamed onto a colliding path.
pub const SIDECAR_FORMAT_TAG: &str = "vcf";

/// On-disk sidecar layout version.
///
/// **Bump this whenever anything changes what the anchors mean** — the splitter's
/// row accounting, the anchor field semantics, the serialized shape. A stale
/// sidecar read as current is silent corruption, and there is no other guard:
/// the decode policy is fingerprinted, but a code change to the splitter itself
/// leaves the policy string identical.
///
/// `2` added [`SourceFingerprint::format_tag`], so every v1 sidecar is rebuilt
/// once. `3` added the header's declared hard-call fields and a policy digest
/// over the hard-call choice.
pub const SIDECAR_FORMAT_VERSION: u32 = 3;

/// Evidence that a sidecar still describes the file it was built from.
///
/// The shared type, aliased under this crate's historical name because that is
/// what the module's docs and its tests call it.
pub type ShardFingerprint = SourceFingerprint;

/// Fingerprint `shard` as it is right now under `options` and `hard_calls`.
fn capture_fingerprint(
    shard: &ShardHandle,
    options: &VcfDecodeOptions,
    hard_calls: Option<HardCallChoice>,
) -> io::Result<ShardFingerprint> {
    SourceFingerprint::capture(
        shard,
        SIDECAR_FORMAT_TAG,
        SIDECAR_FORMAT_VERSION,
        options.policy_fingerprint(hard_calls),
    )
}

/// Why a shard could not be indexed.
#[derive(Debug)]
pub enum ShardIndexError {
    /// The shard could not be read, or a record is unusable; the message names
    /// the shard and the record.
    Io(io::Error),
    /// The hard-call choice cannot be resolved against the shard's header.
    HardCalls(HardCallRuleError),
}

impl From<io::Error> for ShardIndexError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl fmt::Display for ShardIndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(f),
            Self::HardCalls(error) => error.fmt(f),
        }
    }
}

impl error::Error for ShardIndexError {}

/// A byte position a decode can restart from, plus what to discard on arrival.
///
/// Anchors are 16 bytes so a whole-genome shard's table stays in memory
/// comfortably. Fields are public because the seek path in [`crate::source`] is
/// the only consumer and reads all three.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowAnchor {
    /// Where to position the underlying reader.
    ///
    /// For bgzip and BCF shards this is a `bgzf::VirtualPosition` as a `u64`; for
    /// plain text it is a byte offset, which is the same number a virtual
    /// position would carry for a single-block file. The sidecar therefore never
    /// records which, and [`RecordCursor::seek`] handles both.
    pub virtual_position: u64,
    /// Records to read and discard after seeking, before the anchored record.
    ///
    /// Normally zero: the build pass captures a position that is already exactly
    /// a record boundary. Kept because it is what would let a coarser anchor
    /// source — a tabix block offset, say — be added later without a sidecar
    /// format change.
    pub lines_to_skip: u32,
    /// Rows of the anchored record that belong *before* this ordinal.
    ///
    /// Non-zero only when a multiallelic site straddles an anchor boundary. It
    /// is an index into [`SplitPlan::emitted`], **not** an ALT index — those
    /// differ whenever a symbolic ALT was skipped.
    ///
    /// [`SplitPlan::emitted`]: crate::semantics::SplitPlan::emitted
    pub alt_to_skip: u32,
}

/// Where a decode should start, and how far past that point to fast-forward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeekHint {
    /// The anchor to seek to.
    pub anchor: RowAnchor,
    /// Emitted rows to discard after honouring `anchor.alt_to_skip`.
    ///
    /// Zero for any ordinal that is an exact multiple of the stride, which is
    /// every ordinal the parquet writer actually requests. Non-zero only for a
    /// caller asking for an arbitrary ordinal, which the tests do.
    pub rows_to_advance: usize,
}

/// How many ALTs a build pass deliberately dropped, and why.
///
/// Only policies the caller opted into can contribute here: with the defaults
/// every one of these is zero or the build has already failed. Carried in the
/// sidecar so a warm run reports the same numbers as a cold one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkipTally {
    /// ALTs beyond the first, under `MultiallelicPolicy::FirstAltOnly`.
    pub not_first_alt: u64,
    /// Non-literal ALTs, under `SymbolicAltPolicy::Skip`.
    pub symbolic_alt: u64,
    /// Rows on contigs ROAR cannot partition, under `UnknownContigPolicy::Skip`.
    pub unknown_contig: u64,
}

impl SkipTally {
    fn add(&mut self, reason: SkipReason) {
        match reason {
            SkipReason::NotFirstAlt => self.not_first_alt += 1,
            SkipReason::SymbolicAlt => self.symbolic_alt += 1,
            SkipReason::UnknownContig => self.unknown_contig += 1,
        }
    }

    /// Total ALTs dropped.
    pub fn total(&self) -> u64 {
        self.not_first_alt + self.symbolic_alt + self.unknown_contig
    }
}

/// The anchor table for one chromosome within one shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChromAnchors {
    anchors: Vec<RowAnchor>,
    /// Rows **after** the multiallelic split, not VCF lines.
    emitted_rows: usize,
    min_pos: u32,
    max_pos: u32,
}

impl ChromAnchors {
    /// Rows this shard contributes for this chromosome.
    pub fn emitted_rows(&self) -> usize {
        self.emitted_rows
    }

    /// Lowest and highest `POS` seen, inclusive.
    pub fn pos_span(&self) -> (u32, u32) {
        (self.min_pos, self.max_pos)
    }

    /// Number of anchors held, exposed for the memory-footprint assertions.
    pub fn anchor_count(&self) -> usize {
        self.anchors.len()
    }
}

/// A shard made addressable by chromosome-local emitted-row ordinal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardIndex {
    uri: String,
    format: ShardFormat,
    stride: usize,
    sample_ids: Vec<String>,
    /// Keyed by *canonical* chromosome, which is also what the parquet
    /// partition path uses. Non-canonical spellings in the file collapse here,
    /// so `1` and `chr1` in one shard are one chromosome block, not two.
    chroms: HashMap<String, ChromAnchors>,
    /// Chromosomes in the order the file presents them. Not sorted: the build
    /// pass enforces that each block is contiguous, and preserving file order is
    /// what makes that check meaningful to a reader of the sidecar.
    chrom_order: Vec<String>,
    skipped: SkipTally,
    /// What the header declares about the fields a hard-call rule reads, so a
    /// warm run resolves the rule without reading the header.
    declared: DeclaredFields,
    fingerprint: ShardFingerprint,
}

impl ShardIndex {
    /// Build an index by reading the shard once, front to back.
    ///
    /// `stride` should be the run's `rows_per_batch`: the writer only ever
    /// requests ordinals that are multiples of it, so every request then lands
    /// on an exact anchor and no fast-forward is needed at all.
    ///
    /// `hard_calls` is resolved against the header before the first record is
    /// read, and every record that yields a row must carry the field the rule
    /// reads; one that does not is refused naming the shard and the record.
    pub fn build(
        shard: &ShardHandle,
        stride: usize,
        options: &VcfDecodeOptions,
        hard_calls: Option<HardCallChoice>,
    ) -> Result<Self, ShardIndexError> {
        let format = detect_format(shard)?;
        Self::build_as(shard, format, stride, options, hard_calls)
    }

    /// [`Self::build`] with the format already known, skipping re-detection.
    pub fn build_as(
        shard: &ShardHandle,
        format: ShardFormat,
        stride: usize,
        options: &VcfDecodeOptions,
        hard_calls: Option<HardCallChoice>,
    ) -> Result<Self, ShardIndexError> {
        // Captured before the pass, so a shard rewritten *during* indexing
        // produces a sidecar that fails its own fingerprint check next run
        // rather than one that silently describes a file that no longer exists.
        let fingerprint = capture_fingerprint(shard, options, hard_calls)?;

        let stride = stride.max(1);
        let mut cursor = RecordCursor::open_as(shard, format)?;
        let uri = cursor.uri().to_string();
        let sample_ids: Vec<String> = cursor.header().sample_names().iter().cloned().collect();
        let declared = DeclaredFields::of(cursor.header());
        let rule = declared
            .hard_calls(&uri, hard_calls)
            .map_err(ShardIndexError::HardCalls)?;
        let required = FieldReader::new(rule)
            .map_err(|message| io::Error::new(io::ErrorKind::InvalidData, message))?
            .key();
        let splitter = MultiallelicSplitter::new(options);

        let mut chroms: HashMap<String, ChromAnchors> = HashMap::new();
        let mut chrom_order: Vec<String> = Vec::new();
        let mut skipped = SkipTally::default();
        let mut current: Option<String> = None;
        let mut record = RecordBuf::default();
        let mut record_number: u64 = 0;

        loop {
            // Captured *before* the read: this is the position of the record
            // about to be decoded, which is what an anchor must point at.
            let position = cursor.position();
            if !cursor.read(&mut record)? {
                break;
            }
            record_number += 1;

            let plan = splitter
                .plan(&record)
                .map_err(|e| decode_failure(&uri, record_number, &e.to_string()))?;
            for dropped in &plan.skipped {
                skipped.add(dropped.reason);
            }
            if plan.emitted.is_empty() {
                continue;
            }
            let keys = record.samples().keys();
            if !keys.as_ref().contains(required) {
                return Err(decode_failure(
                    &uri,
                    record_number,
                    &format!(
                        "FORMAT carries [{}] but not {required}, which --hard-calls {} reads. \
                         One run reads one field, so every record must carry it",
                        keys.as_ref()
                            .iter()
                            .map(String::as_str)
                            .collect::<Vec<_>>()
                            .join(", "),
                        rule.choice().name(),
                    ),
                )
                .into());
            }

            let raw_chrom = record.reference_sequence_name();
            // Infallible in practice: a non-canonical contig either aborted or
            // emptied the plan above. Handled rather than unwrapped so a future
            // splitter change cannot turn this into a panic in a bulk run.
            let canonical = chromosome::canonical(raw_chrom)
                .ok_or_else(|| {
                    decode_failure(
                        &uri,
                        record_number,
                        &format!("CHROM '{raw_chrom}' is not a recognised chromosome"),
                    )
                })?
                .into_owned();
            let pos = variant_pos(&record, &uri, record_number)?;

            if current.as_deref() != Some(canonical.as_str()) {
                if chroms.contains_key(&canonical) {
                    return Err(decode_failure(
                        &uri,
                        record_number,
                        &format!(
                            "chromosome {canonical} reappears after the file moved on to \
                             another chromosome. Each chromosome must occupy one contiguous \
                             block, because a shard's position span for a chromosome is what \
                             decides whether it overlaps an existing partition. Sort the \
                             input first: `bcftools sort`"
                        ),
                    )
                    .into());
                }
                chrom_order.push(canonical.clone());
                chroms.insert(
                    canonical.clone(),
                    ChromAnchors {
                        anchors: Vec::new(),
                        emitted_rows: 0,
                        min_pos: pos,
                        max_pos: pos,
                    },
                );
                current = Some(canonical.clone());
            }

            let entry = chroms
                .get_mut(&canonical)
                .expect("chromosome entry was just inserted");

            if pos < entry.max_pos {
                return Err(decode_failure(
                    &uri,
                    record_number,
                    &format!(
                        "POS {pos} is below the previous record's {} on {canonical}. \
                         Positions must be non-decreasing within a chromosome, because a \
                         shard advertises one [min, max] span per chromosome and an \
                         out-of-order record would put rows outside it. Sort the input \
                         first: `bcftools sort`",
                        entry.max_pos
                    ),
                )
                .into());
            }
            entry.max_pos = pos;

            for (row_in_record, _alt_index) in plan.emitted.iter().enumerate() {
                if entry.emitted_rows % stride == 0 {
                    entry.anchors.push(RowAnchor {
                        virtual_position: position,
                        lines_to_skip: 0,
                        // Zero except when this record's rows straddle the
                        // boundary, which is the whole reason the field exists.
                        alt_to_skip: row_in_record as u32,
                    });
                }
                entry.emitted_rows += 1;
            }
        }

        let index = Self {
            uri,
            format,
            stride,
            sample_ids,
            chroms,
            chrom_order,
            skipped,
            declared,
            fingerprint,
        };
        debug!(
            "indexed {}: {} records, {} rows across {} chromosomes, {} anchors at stride {}",
            index.uri,
            record_number,
            index.total_emitted_rows(),
            index.chrom_order.len(),
            index.total_anchors(),
            index.stride,
        );
        Ok(index)
    }

    /// Load a sidecar, returning `Ok(None)` when it cannot be reused.
    ///
    /// A sidecar is a cache, so every reason not to trust one — absent, corrupt,
    /// stale, built for another policy, built for another shard, built at a
    /// different stride — resolves to "rebuild it", never to a failed run. The
    /// distinction is logged, because "the sidecar was silently ignored every
    /// time" and "the sidecar was used" have very different performance and are
    /// otherwise indistinguishable.
    pub fn load(
        storage: &dyn StorageBackend,
        sidecar_uri: &str,
        shard: &ShardHandle,
        stride: usize,
        options: &VcfDecodeOptions,
        hard_calls: Option<HardCallChoice>,
    ) -> io::Result<Option<Self>> {
        let Some(index) = load_sidecar::<Self>(storage, sidecar_uri)? else {
            return Ok(None);
        };

        let expected = capture_fingerprint(shard, options, hard_calls)?;
        if index.fingerprint != expected {
            log_sidecar_rejected(
                &shard.uri(),
                sidecar_uri,
                "was built for a different file, format, or decode policy",
            );
            return Ok(None);
        }
        // Not part of the fingerprint because it does not describe the shard —
        // but a table anchored every 500 rows cannot answer a stride-1000 seek
        // any more cheaply than a rebuild, and answering it wrongly is worse.
        if index.stride != stride.max(1) {
            log_sidecar_rejected(
                &shard.uri(),
                sidecar_uri,
                &format!(
                    "has stride {} but this run requested {}",
                    index.stride,
                    stride.max(1)
                ),
            );
            return Ok(None);
        }

        Ok(Some(index))
    }

    /// Write this index as its sidecar.
    ///
    /// Callers treat failure as non-fatal — a read-only shard directory is
    /// normal, and losing the cache is not losing the run.
    pub fn store(&self, storage: &dyn StorageBackend, sidecar_uri: &str) -> io::Result<()> {
        store_sidecar(self, storage, sidecar_uri)
    }

    /// Where to start decoding to reach `ordinal` on `chrom`.
    ///
    /// `None` when the chromosome is absent or the ordinal is at or past its row
    /// count — the caller's cue that the request belongs to another shard.
    pub fn seek_hint(&self, chrom: &str, ordinal: usize) -> Option<SeekHint> {
        let entry = self.chroms.get(chrom)?;
        if ordinal >= entry.emitted_rows {
            return None;
        }
        let anchor_index = ordinal / self.stride;
        let anchor = *entry.anchors.get(anchor_index)?;
        Some(SeekHint {
            anchor,
            rows_to_advance: ordinal - anchor_index * self.stride,
        })
    }

    /// Rows this shard contributes for `chrom`, after the multiallelic split.
    pub fn emitted_rows(&self, chrom: &str) -> usize {
        self.chroms
            .get(chrom)
            .map(ChromAnchors::emitted_rows)
            .unwrap_or(0)
    }

    /// Inclusive `POS` span for `chrom`, or `None` if absent.
    pub fn pos_span(&self, chrom: &str) -> Option<(u32, u32)> {
        self.chroms.get(chrom).map(ChromAnchors::pos_span)
    }

    /// Chromosomes present, in the order the file presents them.
    pub fn chroms(&self) -> &[String] {
        &self.chrom_order
    }

    /// The anchor table for one chromosome.
    pub fn chrom_anchors(&self, chrom: &str) -> Option<&ChromAnchors> {
        self.chroms.get(chrom)
    }

    /// Sample IDs in VCF column order — the order ROAR bitmaps index into.
    pub fn sample_ids(&self) -> &[String] {
        &self.sample_ids
    }

    /// The shard this index describes.
    pub fn uri(&self) -> &str {
        &self.uri
    }

    /// The shard's encoding, cached so per-worker opens skip detection.
    pub fn format(&self) -> ShardFormat {
        self.format
    }

    /// Rows between consecutive anchors.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// ALTs the build pass deliberately dropped.
    pub fn skipped(&self) -> SkipTally {
        self.skipped
    }

    /// The reuse evidence recorded at build time.
    pub fn fingerprint(&self) -> &ShardFingerprint {
        &self.fingerprint
    }

    /// The rule `hard_calls` resolves to for this shard, from what its header
    /// declares.
    pub(crate) fn hard_calls(
        &self,
        hard_calls: Option<HardCallChoice>,
    ) -> Result<HardCallRule, HardCallRuleError> {
        self.declared.hard_calls(&self.uri, hard_calls)
    }

    /// Rows across every chromosome.
    pub fn total_emitted_rows(&self) -> usize {
        self.chroms.values().map(ChromAnchors::emitted_rows).sum()
    }

    /// Anchors held across every chromosome.
    pub fn total_anchors(&self) -> usize {
        self.chroms.values().map(ChromAnchors::anchor_count).sum()
    }
}

/// A record-level failure, named the way an operator needs it: which shard,
/// which record, what went wrong. Record numbers are 1-based to match every
/// other VCF tool.
fn decode_failure(uri: &str, record_number: u64, message: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{uri}: record {record_number}: {message}"),
    )
}

/// A `POS` usable as a ROAR partition position.
///
/// Absent `POS` is legal VCF only for a telomere breakend, which cannot be
/// stored here regardless. `u32` is the schema's own width, so a position past
/// its range is refused rather than truncated into another variant's slot.
fn variant_pos(record: &RecordBuf, uri: &str, record_number: u64) -> io::Result<u32> {
    let position = record
        .variant_start()
        .ok_or_else(|| decode_failure(uri, record_number, "POS is absent"))?;
    u32::try_from(usize::from(position))
        .map_err(|_| decode_failure(uri, record_number, "POS exceeds the 32-bit position column"))
}
