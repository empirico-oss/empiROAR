//! The [`GenotypeBatchSource`] implementation: random access over a sharded VCF
//! cohort.
//!
//! # What the writer asks for, and what a VCF is
//!
//! The parquet writer calls `next_batch(chrom, start, count)` concurrently, out of
//! order, from a rayon pool, having already been told each chromosome's total row
//! count up front. A bgzipped VCF is a single-pass compressed stream. The bridge
//! is [`VcfIngestPlan`]: it gives the cohort's per-chromosome row counts, which
//! shard answers for any cohort-level ordinal, and — through each shard's anchor
//! table — the byte position to seek to for that ordinal.
//!
//! Two consequences shape everything here.
//!
//! **A batch can straddle a shard boundary.** `rows_per_batch` has no relationship
//! to how a cohort happens to be sharded, so one request may need rows from the
//! end of one shard and the start of the next. The read loop walks spans rather
//! than assuming one request maps to one file.
//!
//! **Ordinals count emitted rows, not VCF lines.** A multiallelic site becomes
//! several ROAR rows, so an anchor can land mid-site; [`RowAnchor::alt_to_skip`]
//! says how many of that site's rows already went out. The splitter used here is
//! the plan's own, which is why the plan owns the decode options rather than the
//! caller passing them in again.
//!
//! # Why a decode failure is an `Err`, never an empty batch
//!
//! `next_batch` returns `io::Result<GenotypeBatch>`, and the three outcomes are
//! distinct: an empty batch means "past the end of this chromosome", a partial
//! batch is legitimate (a reference check may drop rows), and `Err` means the read
//! failed. Answering a decode error with an empty batch would let the writer read
//! "no more variants" and commit a silently short chromosome — exactly the
//! partial dataset this path must never produce. So every failure here returns an
//! error carrying the shard URI and the record's own locus, and the chromosome
//! fan-out short-circuits before any metadata commit.

use std::io;
use std::sync::Arc;

use empiroar_core::chromosome;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_core::hard_call_rule::HardCallRule;
use empiroar_genotype_io::parquet_utils::{
    GenotypeBatch, GenotypeBatchSource, OrientedVariantRow, RoarVariantInfo, VariantMetadata,
};
use empiroar_genotype_io::shard_io_pool::ShardReaderPool;
use log::debug;
use noodles::vcf::variant::RecordBuf;
use noodles::vcf::Header;

use crate::cursor::RecordCursor;
use crate::plan::{ShardSpan, VcfIngestPlan};
use crate::report::VcfIngestTally;
use crate::semantics::{MultiallelicSplitter, VcfGenotypeDecoder};

/// Random access over a planned VCF cohort.
///
/// Construction is cheap: all the scanning happened in [`VcfIngestPlan::build`].
pub struct VcfGenotypeSource {
    plan: Arc<VcfIngestPlan>,
    decoder: VcfGenotypeDecoder,
    splitter: MultiallelicSplitter,
    tally: Arc<VcfIngestTally>,
    readers: ShardReaderPool,
}

impl VcfGenotypeSource {
    /// Open a source over an already-validated plan.
    ///
    /// The decode options come from the plan and cannot be overridden, because the
    /// plan's anchors were counted under them: see
    /// [`VcfIngestPlan::decode_options`].
    pub fn open(plan: Arc<VcfIngestPlan>) -> Result<Self, String> {
        Self::with_tally(plan, Arc::new(VcfIngestTally::new()))
    }

    /// [`Self::open`] with a caller-owned tally, so the conversion report can be
    /// read after the source is consumed by the writer's decorator stack.
    pub fn with_tally(
        plan: Arc<VcfIngestPlan>,
        tally: Arc<VcfIngestTally>,
    ) -> Result<Self, String> {
        let decoder = VcfGenotypeDecoder::new(plan.decode_options().clone())?;
        let splitter = decoder.splitter();
        debug!(
            "opened VCF source over {} shard(s), {} chromosome(s)",
            plan.shards().len(),
            plan.chromosomes().len()
        );
        Ok(Self {
            plan,
            decoder,
            splitter,
            tally,
            readers: ShardReaderPool::new(),
        })
    }

    /// The plan this source reads through.
    pub fn plan(&self) -> &Arc<VcfIngestPlan> {
        &self.plan
    }

    /// Live decode counters, for the conversion report.
    pub fn tally(&self) -> &Arc<VcfIngestTally> {
        &self.tally
    }

    /// Read `take` consecutive rows of `chrom` from one shard.
    ///
    /// `local_start` is the shard-local ordinal, which is what the shard's own
    /// anchor table is keyed by.
    fn read_span(
        &self,
        chrom: &str,
        span: ShardSpan,
        local_start: usize,
        take: usize,
        out: &mut Vec<OrientedVariantRow>,
    ) -> io::Result<()> {
        let shard = &self.plan.shards()[span.shard];
        let uri = shard.uri().to_string();
        let format = shard.index.format();
        let hint = shard.index.seek_hint(chrom, local_start).ok_or_else(|| {
            invalid(format!(
                "{uri}: no anchor for {chrom} ordinal {local_start}, but the plan says this \
                 shard answers for it. The index and the plan disagree, which should be \
                 impossible; delete the `.roaridx` sidecar and re-run"
            ))
        })?;

        self.readers.with_handle(
            span.shard,
            || RecordCursor::open_as(&shard.handle, format),
            |cursor: &mut RecordCursor| {
                cursor.seek(hint.anchor.virtual_position)?;
                if hint.anchor.lines_to_skip > 0 {
                    cursor.skip_records(hint.anchor.lines_to_skip)?;
                }
                let header = Arc::clone(cursor.header());

                // Applies to the first record only: it is how far into *that
                // record's* rows the anchor sits.
                let mut skip_in_first = hint.anchor.alt_to_skip as usize;
                // Then any further rows between the anchor and the requested
                // ordinal. Zero for every ordinal the writer actually asks for.
                let mut to_discard = hint.rows_to_advance;

                let mut record = RecordBuf::default();
                let mut emitted = 0usize;
                while emitted < take {
                    if !cursor.read(&mut record)? {
                        return Err(invalid(format!(
                            "{uri}: ran out of records after {emitted} of {take} row(s) for \
                             {chrom} from ordinal {local_start}. The shard is shorter than \
                             its index claims — it was rewritten or truncated since the \
                             index was built"
                        )));
                    }
                    let plan = self
                        .splitter
                        .plan(&record)
                        .map_err(|e| decode_failure(&uri, cursor, &record, &e.to_string()))?;
                    if plan.emitted.is_empty() {
                        // A record the policy drops entirely: it contributed no
                        // ordinals at index time either, so it is simply skipped.
                        continue;
                    }
                    self.check_chromosome(&uri, cursor, &record, chrom)?;

                    let start_row = std::mem::take(&mut skip_in_first);
                    // `>=`, not `>`: an anchor is written *at* one of a record's rows
                    // (`index.rs` sets `alt_to_skip` from a row index), so it never
                    // points past the last one. At exact equality the slice below is
                    // a legal empty slice, so a lax guard would silently roll on to
                    // the next record and serve every later ordinal one record off.
                    if start_row >= plan.emitted.len() {
                        return Err(decode_failure(
                            &uri,
                            cursor,
                            &record,
                            &format!(
                                "the anchor says {start_row} of this record's rows precede \
                                 ordinal {local_start}, but the record yields only {}, so no \
                                 row of it can answer for that ordinal. The splitter's row \
                                 count changed since the index was built",
                                plan.emitted.len()
                            ),
                        ));
                    }

                    for &alt_index in &plan.emitted[start_row..] {
                        if to_discard > 0 {
                            to_discard -= 1;
                            continue;
                        }
                        out.push(self.build_row(&uri, cursor, &record, &header, alt_index)?);
                        emitted += 1;
                        if emitted == take {
                            break;
                        }
                    }
                }
                Ok(())
            },
        )
    }

    /// Build one ROAR row for one ALT of one record.
    fn build_row(
        &self,
        uri: &str,
        cursor: &RecordCursor,
        record: &RecordBuf,
        header: &Header,
        alt_index: usize,
    ) -> io::Result<OrientedVariantRow> {
        let chrom = canonical_chrom(uri, cursor, record)?;
        let pos = variant_pos(uri, cursor, record)?;
        let ref_allele = record.reference_bases().to_string();
        let alts: &[String] = record.alternate_bases().as_ref();
        let alt_allele = alts
            .get(alt_index)
            .ok_or_else(|| {
                decode_failure(
                    uri,
                    cursor,
                    record,
                    &format!(
                        "ALT index {alt_index} is past the record's {} ALT(s)",
                        alts.len()
                    ),
                )
            })?
            .clone();

        // Always rewritten, never carried over from the VCF ID column: after the
        // multiallelic split one VCF ID would name several rows, and every
        // downstream join keys on this canonical form. See the crate docs.
        let id = format!("{chrom}:{pos}:{ref_allele}:{alt_allele}");

        let mut genotype = ETXRoaringGenotype::new(id.clone());
        self.decoder
            .decode(record, header, alt_index, &mut genotype)
            .map_err(|e| decode_failure(uri, cursor, record, &e.to_string()))?;
        self.tally.record_row();

        let metadata = VariantMetadata {
            chrom,
            pos,
            id,
            ref_allele,
            alt_allele,
            info: RoarVariantInfo::empty(),
        };
        // `try_new` rather than `new`: the decoder's contract is that it leaves the
        // genotype ALT-encoded, and VCF REF/ALT are definitional so nothing here
        // may quietly re-orient. `new` would overwrite a disagreement; this
        // reports it.
        OrientedVariantRow::try_new(metadata, VariantOrientation::ALT_ENCODED, genotype).map_err(
            |e| {
                decode_failure(
                    uri,
                    cursor,
                    record,
                    &format!("decoded genotype is not ALT-encoded: {e}"),
                )
            },
        )
    }

    /// A record from another chromosome means the index and the file disagree.
    fn check_chromosome(
        &self,
        uri: &str,
        cursor: &RecordCursor,
        record: &RecordBuf,
        wanted: &str,
    ) -> io::Result<()> {
        let found = canonical_chrom(uri, cursor, record)?;
        if found == wanted {
            return Ok(());
        }
        Err(decode_failure(
            uri,
            cursor,
            record,
            &format!(
                "expected a {wanted} record but found {found}. The shard's chromosome blocks \
                 no longer match its index — the file was rewritten or re-sorted since the \
                 index was built"
            ),
        ))
    }
}

impl GenotypeBatchSource for VcfGenotypeSource {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let total = self.plan.rows_per_chrom(chrom);
        // The well-defined end-of-chromosome signal, and the only empty batch this
        // source ever returns. Every other outcome is rows or an error.
        if count == 0 || start >= total {
            return Ok(GenotypeBatch::default());
        }
        let end = (start + count).min(total);

        let mut rows = Vec::with_capacity(end - start);
        let mut ordinal = start;
        while ordinal < end {
            let span = self.plan.locate_span(chrom, ordinal).ok_or_else(|| {
                io::Error::other(format!(
                    "VCF ingest failed: no shard answers for {chrom} ordinal {ordinal}, though \
                     the plan reports {total} row(s) on it"
                ))
            })?;
            // A request rarely aligns with the sharding, so a batch is served from
            // as many shards as it spans.
            let take = (end - ordinal).min(span.end() - ordinal);
            self.read_span(chrom, span, ordinal - span.start, take, &mut rows)
                .map_err(|e| io::Error::other(format!("VCF ingest failed: {e}")))?;
            ordinal += take;
        }
        Ok(GenotypeBatch::new(rows))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.plan.chromosomes().to_vec()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.plan.rows_per_chrom(chrom)
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.plan.sample_ids().to_vec()
    }

    fn hard_calls(&self) -> Option<HardCallRule> {
        Some(self.plan.hard_calls())
    }
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// The record's canonical chromosome, or an error naming where it came from.
fn canonical_chrom(uri: &str, cursor: &RecordCursor, record: &RecordBuf) -> io::Result<String> {
    let raw = record.reference_sequence_name();
    chromosome::canonical(raw)
        .map(|c| c.into_owned())
        .ok_or_else(|| {
            decode_failure(
                uri,
                cursor,
                record,
                &format!("CHROM '{raw}' is not a chromosome ROAR can partition on"),
            )
        })
}

fn variant_pos(uri: &str, cursor: &RecordCursor, record: &RecordBuf) -> io::Result<u32> {
    let position = record
        .variant_start()
        .ok_or_else(|| decode_failure(uri, cursor, record, "POS is absent"))?;
    u32::try_from(usize::from(position)).map_err(|_| {
        decode_failure(
            uri,
            cursor,
            record,
            "POS exceeds the 32-bit position column",
        )
    })
}

/// Locate a failure precisely enough to find it in the file.
///
/// A record number alone is not enough on this path: reads start from a seek, so
/// the cursor's count is "records since the seek", not a line number in the shard.
/// The record's own `CHROM`/`POS` is what a user can actually grep for, so it
/// leads — with the seek-relative count and the anchor position behind it for
/// anyone debugging the index itself.
fn decode_failure(
    uri: &str,
    cursor: &RecordCursor,
    record: &RecordBuf,
    message: &str,
) -> io::Error {
    let locus = match record.variant_start() {
        Some(pos) => format!("{}:{}", record.reference_sequence_name(), usize::from(pos)),
        None => format!("{}:<no POS>", record.reference_sequence_name()),
    };
    invalid(format!(
        "{uri}: at {locus} (record {} after the seek to position {}): {message}",
        cursor.records_read(),
        cursor.position(),
    ))
}
