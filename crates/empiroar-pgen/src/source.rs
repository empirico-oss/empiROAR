//! The [`GenotypeBatchSource`] implementation: random access over a sharded
//! PGEN cohort.
//!
//! # The constraint that shapes this file
//!
//! `next_batch(chrom, start, count)` is stateless random access, called
//! concurrently and out of order from a rayon pool. For VCF and BGEN that is
//! only an indexing problem. For PGEN it is also a *dependency* problem: an
//! LD-compressed record stores nothing but its differences from the most recent
//! non-LD-compressed record, and that base may be hundreds of variants earlier —
//! possibly in a different chromosome, since a `.pvar` orders variants by
//! position and the `.pgen` follows it.
//!
//! Two consequences.
//!
//! **One file must be served by one source.** Splitting a `.pgen` by chromosome
//! across separate sources would put a record's base outside the source that
//! needs it. The per-chromosome fan-out therefore shares one
//! `Arc<PgenGenotypeSource>` — which is what `impl GenotypeBatchSource for
//! Arc<S>` in `empiroar-genotype-io` exists for.
//!
//! **A batch may have to decode a record it will not emit.** Reading variant *n*
//! can require decoding its base first. The base is cached per worker thread, so
//! a run of LD records sharing one base pays for it once rather than once each;
//! measured on a `plink2 --make-pgen` fixture, 42 of 60 records were
//! LD-compressed against 18 bases, so the caching is not a micro-optimisation.
//!
//! # Why a decode failure is an `Err`, never an empty batch
//!
//! An empty batch means "past the end of this chromosome" and nothing else. The
//! writer treats one as the end of the data and commits, so a failure reported
//! that way becomes a silently truncated dataset with a zero exit code.

use std::cell::RefCell;
use std::io::{self, SeekFrom};
use std::sync::Arc;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_genotype_io::parquet_utils::{
    GenotypeBatch, GenotypeBatchSource, OrientedVariantRow, RoarVariantInfo, VariantMetadata,
};
use empiroar_genotype_io::shard_io_pool::ShardReaderPool;
use empiroar_storage::shard_reader::ReadSeek;
use log::debug;

use crate::decode::{decode_main_track, MainTrackEncoding};
use crate::error::PgenError;
use crate::header::PgenHeader;
use crate::plan::{PgenIngestPlan, PgenShard};
use crate::pvar::{PvarCursor, PvarVariant};
use crate::report::PgenIngestTally;
use crate::HardCallCategory;

thread_local! {
    /// Decode scratch, reused across every variant this thread touches, so a
    /// batch allocates nothing per row.
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

#[derive(Default)]
struct Scratch {
    body: Vec<u8>,
    calls: Vec<HardCallCategory>,
    variants: Vec<PvarVariant>,
    base: BaseCache,
}

/// The most recently decoded non-LD record, kept so a run of LD records that
/// all patch it decodes it once.
#[derive(Default)]
struct BaseCache {
    shard: usize,
    variant: Option<u32>,
    calls: Vec<HardCallCategory>,
}

impl BaseCache {
    fn holds(&self, shard: usize, variant: u32) -> bool {
        self.shard == shard && self.variant == Some(variant)
    }

    fn store(&mut self, shard: usize, variant: u32, calls: &[HardCallCategory]) {
        self.shard = shard;
        self.variant = Some(variant);
        self.calls.clear();
        self.calls.extend_from_slice(calls);
    }
}

/// Random access over a planned PGEN cohort.
///
/// Construction is cheap: everything expensive happened in
/// [`PgenIngestPlan::build`].
pub struct PgenGenotypeSource {
    plan: Arc<PgenIngestPlan>,
    tally: Arc<PgenIngestTally>,
    genotypes: ShardReaderPool,
    /// A separate pool, so a `.pgen` reader and a `.pvar` cursor for the same
    /// shard never evict one another.
    variants: ShardReaderPool,
}

impl PgenGenotypeSource {
    pub fn open(plan: Arc<PgenIngestPlan>) -> Self {
        Self::with_tally(plan, Arc::new(PgenIngestTally::new()))
    }

    /// [`Self::open`] with a caller-owned tally, so the ingest report can be
    /// read after the source is consumed by the writer's decorator stack.
    pub fn with_tally(plan: Arc<PgenIngestPlan>, tally: Arc<PgenIngestTally>) -> Self {
        debug!(
            "opened PGEN source over {} shard(s), {} chromosome(s)",
            plan.shards().len(),
            plan.chromosomes().len()
        );
        Self {
            plan,
            tally,
            genotypes: ShardReaderPool::new(),
            variants: ShardReaderPool::new(),
        }
    }

    pub fn plan(&self) -> &Arc<PgenIngestPlan> {
        &self.plan
    }

    pub fn tally(&self) -> &Arc<PgenIngestTally> {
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
        let shard: &PgenShard = &self.plan.shards()[shard_index];
        let uri = shard.uri();

        let first_variant = shard
            .pvar
            .variant_index_for(chrom, local_start)
            .ok_or_else(|| {
                invalid(format!(
                    "{uri}: no variant answers for {chrom} ordinal {local_start}, but the plan \
                     says this shard does. The .pvar and the plan disagree, which should be \
                     impossible"
                ))
            })?;
        // A chromosome is normally one contiguous run of variant indices, so
        // this is the whole request; an interleaved `.pvar` splits it.
        let contiguous = shard.pvar.contiguous_from(chrom, local_start).min(take);
        if contiguous == 0 {
            return Err(invalid(format!(
                "{uri}: {chrom} ordinal {local_start} resolves to no variants"
            )));
        }

        SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let Scratch {
                body,
                calls,
                variants,
                base,
            } = &mut *scratch;

            self.variants.with_handle(
                shard_index,
                || {
                    shard
                        .pvar
                        .open_cursor(&shard.pvar_handle)
                        .map_err(io::Error::from)
                },
                |cursor: &mut PvarCursor| {
                    cursor
                        .read(&shard.pvar, first_variant, contiguous, variants)
                        .map_err(io::Error::from)
                },
            )?;

            self.genotypes.with_handle(
                shard_index,
                || shard.handle.open(),
                |reader: &mut Box<dyn ReadSeek>| {
                    for (offset, metadata) in variants.iter().enumerate().take(contiguous) {
                        let variant_index = first_variant + offset as u32;
                        decode_one(
                            &shard.header,
                            shard_index,
                            variant_index,
                            reader.as_mut(),
                            body,
                            base,
                            calls,
                            &self.tally,
                        )
                        .map_err(|e| decode_failure(&uri, chrom, variant_index, &e))?;

                        out.push(build_row(metadata, calls, &self.tally));
                    }
                    Ok(())
                },
            )
        })?;

        // An interleaved `.pvar` leaves part of the request unserved; finish it
        // from the next run rather than silently returning a short batch.
        if contiguous < take {
            return self.read_span(
                chrom,
                shard_index,
                local_start + contiguous,
                take - contiguous,
                out,
            );
        }
        Ok(())
    }
}

/// Decode variant `variant_index`, resolving and caching its LD base if needed.
#[allow(clippy::too_many_arguments)]
fn decode_one(
    header: &PgenHeader,
    shard_index: usize,
    variant_index: u32,
    reader: &mut dyn ReadSeek,
    body: &mut Vec<u8>,
    base: &mut BaseCache,
    calls: &mut Vec<HardCallCategory>,
    tally: &PgenIngestTally,
) -> Result<(), PgenError> {
    let location = header.record_location(variant_index)?;
    let encoding = encoding_of(header, location.record_type)?;
    // Counted per emitted variant, not per decode: a base decoded on behalf of
    // an LD record was already counted when it was read in its own right, and
    // counting it twice would make the report's encoding histogram disagree
    // with its row count.
    tally.record_encoding(encoding);

    if encoding.needs_base() {
        let base_index = header.ld_base_of(variant_index)?.ok_or_else(|| {
            PgenError::malformed(format!(
                "variant #{variant_index} is LD-compressed but no base was resolved for it"
            ))
        })?;
        if !base.holds(shard_index, base_index) {
            let base_location = header.record_location(base_index)?;
            let base_encoding = encoding_of(header, base_location.record_type)?;
            read_body(reader, base_location.offset, base_location.length, body)?;
            decode_main_track(body, base_encoding, header.sample_count(), None, calls)?;
            base.store(shard_index, base_index, calls);
        }
    }

    read_body(reader, location.offset, location.length, body)?;
    let base_slice = encoding.needs_base().then_some(base.calls.as_slice());
    decode_main_track(body, encoding, header.sample_count(), base_slice, calls)
}

fn encoding_of(
    header: &PgenHeader,
    record_type: crate::RecordType,
) -> Result<MainTrackEncoding, PgenError> {
    if header.uses_plink1_codes() {
        return Ok(MainTrackEncoding::Plink1);
    }
    Ok(MainTrackEncoding::Pgen(record_type.main_track()?))
}

fn read_body(
    reader: &mut dyn ReadSeek,
    offset: u64,
    length: u64,
    body: &mut Vec<u8>,
) -> Result<(), PgenError> {
    let length = usize::try_from(length)
        .map_err(|_| PgenError::malformed("a variant record is larger than this address space"))?;
    body.clear();
    body.resize(length, 0);
    reader
        .seek(SeekFrom::Start(offset))
        .map_err(|e| PgenError::truncated("a variant record", e))?;
    reader
        .read_exact(body)
        .map_err(|e| PgenError::truncated("a variant record", e))
}

/// Build one ROAR row from decoded calls and the `.pvar`'s identity.
fn build_row(
    variant: &PvarVariant,
    calls: &[HardCallCategory],
    tally: &PgenIngestTally,
) -> OrientedVariantRow {
    let id = variant.roar_id();
    let mut genotype = ETXRoaringGenotype::new(id.clone());

    let mut hom_ref = 0u64;
    let mut het = 0u64;
    let mut hom_alt = 0u64;
    let mut missing = 0u64;
    for (sample, call) in calls.iter().enumerate() {
        let sample = sample as u32;
        match call {
            HardCallCategory::HomRef => hom_ref += 1,
            HardCallCategory::Het => {
                genotype.hets.add(sample);
                het += 1;
            }
            HardCallCategory::HomAlt => {
                genotype.encoded_homs.add(sample);
                hom_alt += 1;
            }
            HardCallCategory::Missing => {
                genotype.missings.add(sample);
                missing += 1;
            }
        }
    }
    tally.record_calls(hom_ref, het, hom_alt, missing);

    let metadata = VariantMetadata {
        chrom: variant.chrom.clone(),
        pos: variant.pos,
        id,
        ref_allele: variant.ref_allele.clone(),
        alt_allele: variant.alt_allele.clone(),
        info: RoarVariantInfo::empty(),
    };
    // The `.pvar` names REF and ALT explicitly, so the decoder leaves the row
    // ALT-encoded and nothing here may quietly re-orient it. `new` would
    // overwrite a disagreement where `try_new` reports one — but the genotype
    // was built from scratch above, so the orientation cannot disagree.
    OrientedVariantRow::new(metadata, VariantOrientation::ALT_ENCODED, genotype)
}

impl GenotypeBatchSource for PgenGenotypeSource {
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
                    "PGEN ingest failed: no shard answers for {chrom} ordinal {ordinal}, though \
                     the plan reports {total} row(s) on it"
                ))
            })?;
            // A request rarely aligns with the sharding, so a batch is served
            // from as many shards as it spans.
            let take = (end - ordinal).min(span.end() - ordinal);
            self.read_span(chrom, span.shard, ordinal - span.start, take, &mut rows)
                .map_err(|e| io::Error::other(format!("PGEN ingest failed: {e}")))?;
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
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Locate a failure precisely enough to find it in the file.
fn decode_failure(uri: &str, chrom: &str, variant_index: u32, error: &PgenError) -> io::Error {
    invalid(format!(
        "{uri}: decoding {chrom} variant #{variant_index}: {error}"
    ))
}
