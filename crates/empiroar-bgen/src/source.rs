//! The [`GenotypeBatchSource`] implementation: random access over a sharded
//! BGEN cohort.
//!
//! # What the writer asks for, and what a BGEN is
//!
//! The parquet writer calls `next_batch(chrom, start, count)` concurrently, out
//! of order, from a rayon pool, having already been told each chromosome's total
//! row count. A BGEN is a stream of variable-length blocks. The bridge is
//! [`BgenIngestPlan`]: it gives the cohort's per-chromosome row counts, which
//! shard answers for any ordinal, and — through each shard's anchor table — the
//! byte offset to seek to.
//!
//! Two consequences shape everything here.
//!
//! **A batch can straddle a shard boundary.** `rows_per_batch` has no
//! relationship to how a cohort happens to be sharded, so one request may need
//! rows from the end of one shard and the start of the next. The read loop walks
//! spans rather than assuming one request maps to one file.
//!
//! **Ordinals count emitted rows, not variants.** A multiallelic site becomes
//! several ROAR rows, so an anchor can land mid-site; [`BgenAnchor::alt_to_skip`]
//! says how many of that site's rows already went out.
//!
//! # Why a decode failure is an `Err`, never an empty batch
//!
//! The three outcomes are distinct: an empty batch means "past the end of this
//! chromosome", a partial batch is legitimate, and `Err` means the read failed.
//! Answering a decode error with an empty batch would let the writer read "no
//! more variants" and commit a silently short chromosome — exactly the partial
//! dataset this path must never produce.

use std::cell::RefCell;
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
use empiroar_storage::shard_reader::ReadSeek;
use log::debug;

use crate::decode::{decode_layout1_into, decode_layout2_into, DecodeBuffers, Layout2Block};
use crate::error::BgenError;
use crate::plan::{BgenIngestPlan, IndexedShard};
use crate::report::BgenIngestTally;
use crate::scan::{emitted_alt_indices, BgenAnchor};
use crate::spec::{
    decompress_into, read_exact_into, GenotypeBlockFraming, Layout, VariantIdentity,
};

thread_local! {
    /// Decode scratch, reused across every variant this thread touches.
    static BUFFERS: RefCell<ReaderBuffers> = RefCell::new(ReaderBuffers::default());
}

/// Byte buffers reused across variants so a batch allocates nothing per row.
#[derive(Default)]
struct ReaderBuffers {
    compressed: Vec<u8>,
    decompressed: Vec<u8>,
    decode: DecodeBuffers,
}

/// Random access over a planned BGEN cohort.
///
/// Construction is cheap: all the scanning happened in [`BgenIngestPlan::build`].
pub struct BgenGenotypeSource {
    plan: Arc<BgenIngestPlan>,
    tally: Arc<BgenIngestTally>,
    readers: ShardReaderPool,
}

impl BgenGenotypeSource {
    pub fn open(plan: Arc<BgenIngestPlan>) -> Self {
        Self::with_tally(plan, Arc::new(BgenIngestTally::new()))
    }

    /// [`Self::open`] with a caller-owned tally, so the ingest report can be read
    /// after the source is consumed by the writer's decorator stack.
    pub fn with_tally(plan: Arc<BgenIngestPlan>, tally: Arc<BgenIngestTally>) -> Self {
        debug!(
            "opened BGEN source over {} shard(s), {} chromosome(s)",
            plan.shards().len(),
            plan.chromosomes().len()
        );
        Self {
            plan,
            tally,
            readers: ShardReaderPool::new(),
        }
    }

    pub fn plan(&self) -> &Arc<BgenIngestPlan> {
        &self.plan
    }

    pub fn tally(&self) -> &Arc<BgenIngestTally> {
        &self.tally
    }

    /// Read `take` consecutive rows of `chrom` from one shard.
    fn read_span(
        &self,
        chrom: &str,
        shard_index: usize,
        local_start: usize,
        take: usize,
        out: &mut Vec<OrientedVariantRow>,
    ) -> io::Result<()> {
        let shard: &IndexedShard = &self.plan.shards()[shard_index];
        let uri = shard.uri().to_string();
        let index = &shard.index;
        let options = self.plan.decode_options();
        let sample_count = index.sample_count();

        let hint = index.seek_hint(chrom, local_start).ok_or_else(|| {
            invalid(format!(
                "{uri}: no anchor for {chrom} ordinal {local_start}, but the plan says this \
                 shard answers for it. The index and the plan disagree, which should be \
                 impossible; delete the `.roaridx` sidecar and re-run"
            ))
        })?;

        self.readers.with_handle(
            shard_index,
            || shard.handle.open(),
            |reader: &mut Box<dyn ReadSeek>| {
                BUFFERS.with(|cell| {
                    let mut buffers = cell.borrow_mut();
                    let ReaderBuffers {
                        compressed,
                        decompressed,
                        decode,
                    } = &mut *buffers;

                    seek_to(reader, hint.anchor)?;
                    let mut skip_in_first = hint.anchor.alt_to_skip as usize;
                    let mut to_discard = hint.rows_to_advance;
                    let mut emitted = 0usize;

                    while emitted < take {
                        let identity = VariantIdentity::parse(
                            reader,
                            index.layout(),
                            index.leading_sample_count(),
                            sample_count,
                        )
                        .map_err(|e| decode_failure(&uri, chrom, local_start, &e))?;
                        let framing = GenotypeBlockFraming::parse(
                            reader,
                            index.layout(),
                            index.compression(),
                            sample_count,
                        )
                        .map_err(|e| decode_failure(&uri, chrom, local_start, &e))?;

                        read_exact_into(reader, framing.compressed_len, compressed)?;

                        let alts = emitted_alt_indices(&identity, options);
                        if alts.is_empty() {
                            // A variant the policy drops entirely: it contributed
                            // no ordinals at index time either, so it is skipped.
                            continue;
                        }

                        let canonical = canonical_chrom(&uri, &identity)?;
                        if canonical != chrom {
                            return Err(invalid(format!(
                                "{uri}: expected a {chrom} variant at {}:{} but found \
                                 {canonical}. The shard's chromosome blocks no longer match \
                                 its index — it was rewritten or re-sorted since the index \
                                 was built",
                                identity.chromosome, identity.position
                            )));
                        }

                        let start_row = std::mem::take(&mut skip_in_first);
                        // `>=`, not `>`: an anchor is written *at* one of a
                        // variant's rows, so it never points past the last one.
                        // At exact equality the slice below is a legal empty
                        // slice, so a lax guard would roll on to the next variant
                        // and serve every later ordinal one variant off.
                        if start_row >= alts.len() {
                            return Err(invalid(format!(
                                "{uri}: the anchor says {start_row} of the variant at {}:{} \
                                 precede ordinal {local_start}, but it yields only {}. The row \
                                 accounting changed since the index was built",
                                identity.chromosome,
                                identity.position,
                                alts.len()
                            )));
                        }

                        decompress_into(
                            index.compression(),
                            compressed,
                            framing.uncompressed_len,
                            decompressed,
                        )
                        .map_err(|e| decode_failure(&uri, chrom, local_start, &e))?;

                        let layout2 = if index.layout() == Layout::V2 {
                            let parsed = Layout2Block::parse(
                                decompressed,
                                sample_count,
                                identity.alleles.len() as u16,
                            )
                            .map_err(|e| decode_failure(&uri, chrom, local_start, &e))?;
                            let source_missing = parsed
                                .ploidy_missing
                                .iter()
                                .filter(|byte| *byte & 0b1000_0000 != 0)
                                .count() as u64;
                            // Once per variant block: a multiallelic split emits
                            // several rows from the same payload.
                            self.tally.record_source_missing(source_missing);
                            Some(parsed)
                        } else {
                            None
                        };

                        for &alt_index in &alts[start_row..] {
                            if to_discard > 0 {
                                to_discard -= 1;
                                continue;
                            }
                            let row = self.build_row(
                                &uri,
                                &identity,
                                alt_index,
                                index.layout(),
                                sample_count,
                                decompressed,
                                layout2.as_ref(),
                                decode,
                            )?;
                            out.push(row);
                            emitted += 1;
                            if emitted == take {
                                break;
                            }
                        }
                    }
                    Ok(())
                })
            },
        )
    }

    /// Build one ROAR row for one ALT of one variant.
    #[allow(clippy::too_many_arguments)]
    fn build_row(
        &self,
        uri: &str,
        identity: &VariantIdentity,
        alt_index: usize,
        layout: Layout,
        sample_count: u32,
        block: &[u8],
        layout2: Option<&Layout2Block<'_>>,
        buffers: &mut DecodeBuffers,
    ) -> io::Result<OrientedVariantRow> {
        let rule = self.plan.call_rule();
        let chrom = canonical_chrom(uri, identity)?;
        let pos = identity.position;
        let ref_allele = identity.alleles[0].clone();
        let alt_allele = identity.alleles[alt_index + 1].clone();

        // Always rewritten, never carried over from the BGEN ID or rsID columns:
        // after a multiallelic split one ID would name several rows, and every
        // downstream join keys on this canonical form.
        let id = format!("{chrom}:{pos}:{ref_allele}:{alt_allele}");
        let mut genotype = ETXRoaringGenotype::new(id.clone());

        let phased = match layout {
            Layout::V1 => {
                decode_layout1_into(block, sample_count, rule, buffers, &mut genotype)
                    .map_err(|e| decode_failure(uri, &chrom, pos as usize, &e))?;
                false
            }
            Layout::V2 => {
                let parsed = layout2.ok_or_else(|| {
                    invalid(format!(
                        "{uri}: layout-2 decode reached build_row without a parsed block"
                    ))
                })?;
                decode_layout2_into(parsed, rule, buffers, alt_index, &mut genotype)
                    .map_err(|e| decode_failure(uri, &chrom, pos as usize, &e))?;
                parsed.phased
            }
        };

        let het = genotype.hets.cardinality();
        let hom_alt = genotype.encoded_homs.cardinality();
        let missing = genotype.missings.cardinality();
        let hom_ref = u64::from(sample_count).saturating_sub(het + hom_alt + missing);
        self.tally.record_calls(hom_ref, het, hom_alt, missing);
        self.tally.record_row(phased);

        let metadata = VariantMetadata {
            chrom,
            pos,
            id,
            ref_allele,
            alt_allele,
            info: RoarVariantInfo::empty(),
        };
        // `try_new` rather than `new`: BGEN allele 0 is REF by definition, so the
        // decoder leaves the row ALT-encoded and nothing here may quietly
        // re-orient it. `new` would overwrite a disagreement; this reports it.
        OrientedVariantRow::try_new(metadata, VariantOrientation::ALT_ENCODED, genotype)
            .map_err(|e| invalid(format!("{uri}: decoded genotype is not ALT-encoded: {e}")))
    }
}

impl GenotypeBatchSource for BgenGenotypeSource {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let total = self.plan.rows_per_chrom(chrom);
        // The well-defined end-of-chromosome signal, and the only empty batch
        // this source ever returns.
        if count == 0 || start >= total {
            return Ok(GenotypeBatch::default());
        }
        let end = (start + count).min(total);

        let mut rows = Vec::with_capacity(end - start);
        let mut ordinal = start;
        while ordinal < end {
            let span = self.plan.locate_span(chrom, ordinal).ok_or_else(|| {
                io::Error::other(format!(
                    "BGEN ingest failed: no shard answers for {chrom} ordinal {ordinal}, though \
                     the plan reports {total} row(s) on it"
                ))
            })?;
            // A request rarely aligns with the sharding, so a batch is served
            // from as many shards as it spans.
            let take = (end - ordinal).min(span.end() - ordinal);
            self.read_span(chrom, span.shard, ordinal - span.start, take, &mut rows)
                .map_err(|e| io::Error::other(format!("BGEN ingest failed: {e}")))?;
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

fn seek_to(reader: &mut dyn ReadSeek, anchor: BgenAnchor) -> io::Result<()> {
    use std::io::SeekFrom;
    reader.seek(SeekFrom::Start(anchor.byte_offset))?;
    Ok(())
}

fn canonical_chrom(uri: &str, identity: &VariantIdentity) -> io::Result<String> {
    chromosome::canonical(&identity.chromosome)
        .map(|c| c.into_owned())
        .ok_or_else(|| {
            invalid(format!(
                "{uri}: variant '{}' is on chromosome '{}', which ROAR cannot partition on",
                identity.variant_id, identity.chromosome
            ))
        })
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Locate a failure precisely enough to find it in the file.
fn decode_failure(uri: &str, chrom: &str, ordinal: usize, error: &BgenError) -> io::Error {
    invalid(format!(
        "{uri}: decoding {chrom} from ordinal {ordinal}: {error}"
    ))
}
