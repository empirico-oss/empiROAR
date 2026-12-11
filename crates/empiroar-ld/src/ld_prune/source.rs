//! Production [`VariantSource`] implementations for the LD-prune engine.
//!
//! Two production sources, both yielding QC-passing variants in monotonic
//! seq order:
//!
//! - [`BlockDecodingSource`] decodes one block at a time synchronously on
//!   the consumer thread. Zero-dependency reference used by the greedy
//!   strategy (whose outer cross-chromosome parallelism would oversubscribe
//!   the box if each chromosome also spun up a decoder thread) and by
//!   tests that need deterministic single-threaded behaviour.
//! - [`PrefetchingBlockSource`] wraps
//!   [`empiroar_genotype_io::block_prefetch::PrefetchingBlockScanner`] so
//!   decode + intra-block sort run on a background thread with a bounded
//!   queue. Used by the parallel two-phase strategy so block decode
//!   overlaps with Phase 1 compute on the rayon pool. QC + monotonic seq
//!   + `ChromosomeStats` stay on the consumer thread so the resulting
//!   `PreparedVariant` stream — and the on-disk output that derives from
//!   it — is identical to the synchronous reference.

use std::collections::HashSet;
use std::sync::Arc;
use std::vec::IntoIter;

use rayon::prelude::*;

use crate::packed_dense::pack;
use crate::parquet_ld::extract_position;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::block_prefetch::{
    DecodeExecutor, PrefetchConfig, PrefetchingBlockScanner,
};
use empiroar_genotype_io::genetic_entity_repo::{BlockMetadata, ParquetGenotypeRepository};
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;

use super::kernel::{evaluate_variant_qc_reindexed, QcDecision};
use super::model::{ChromContext, PreparedVariant, VariantSource};
use super::ChromosomeStats;

/// One decoded block sorted by position, ready for the consumer's QC pass.
/// Worker yields these into the prefetch channel; consumer drains them
/// one variant at a time.
type SortedBlockVariants = Vec<(u64, ETXRoaringGenotype)>;

/// Streams variants out of a chromosome's planned blocks. Each call to
/// [`VariantSource::next_prepared`] returns the next QC-passing variant in
/// `(block, position)` order; blocks are decoded lazily as the previous
/// one is exhausted.
pub(crate) struct BlockDecodingSource<'a> {
    chrom: &'a str,
    blocks: &'a [&'a BlockMetadata],
    total_samples_for_ld: u32,
    qc: &'a SampleSetVariantQcConfig,
    allowlist: Option<&'a HashSet<String>>,
    dense_fast_path_on: bool,
    pack_gated: bool,
    next_block_idx: usize,
    current_block: IntoIter<PreparedVariant>,
    next_seq: usize,
    stats: ChromosomeStats,
}

impl<'a> BlockDecodingSource<'a> {
    pub fn new(
        chrom: &'a str,
        blocks: &'a [&'a BlockMetadata],
        total_samples_for_ld: u32,
        qc: &'a SampleSetVariantQcConfig,
        allowlist: Option<&'a HashSet<String>>,
        dense_fast_path_on: bool,
        pack_gated: bool,
    ) -> Self {
        Self {
            chrom,
            blocks,
            total_samples_for_ld,
            qc,
            allowlist,
            dense_fast_path_on,
            pack_gated,
            next_block_idx: 0,
            current_block: Vec::new().into_iter(),
            next_seq: 0,
            stats: ChromosomeStats::default(),
        }
    }

    /// Decode the next block (skipping malformed blocks, but stopping on
    /// cancellation) and load its sorted variants into `current_block`.
    /// Returns `false` when no more blocks remain.
    fn advance_block(&mut self) -> bool {
        self.advance_block_with(decode_and_sort_block)
    }

    fn advance_block_with(
        &mut self,
        mut decode: impl FnMut(
            &BlockMetadata,
        ) -> empiroar_genotype_io::genetic_entity_repo::GenericResult<
            SortedBlockVariants,
        >,
    ) -> bool {
        while self.next_block_idx < self.blocks.len() {
            let block = self.blocks[self.next_block_idx];
            self.next_block_idx += 1;
            match decode(block) {
                Ok(variants) => {
                    let prepared = prepare_block_variants(
                        &mut self.next_seq,
                        &mut self.stats,
                        self.qc,
                        self.total_samples_for_ld,
                        self.allowlist,
                        self.dense_fast_path_on,
                        self.pack_gated,
                        variants,
                    );
                    self.current_block = prepared.into_iter();
                    return true;
                }
                Err(err) => {
                    if is_cancellation_error(err.as_ref()) {
                        self.next_block_idx = self.blocks.len();
                        return false;
                    }
                    log_decode_failure(self.chrom, block.block_index, &err);
                    // continue: try the next block
                }
            }
        }
        false
    }
}

impl<'a> VariantSource for BlockDecodingSource<'a> {
    fn next_prepared(&mut self) -> Option<PreparedVariant> {
        loop {
            if let Some(prepared) = self.current_block.next() {
                return Some(prepared);
            }
            if !self.advance_block() {
                return None;
            }
        }
    }

    fn stats(&self) -> ChromosomeStats {
        self.stats.clone()
    }
}

// --- prefetching production source ---

/// Decoded-block stream over [`PrefetchingBlockScanner`].
///
/// The scanner owns the worker, bounded channel, and `decode_width` chunk
/// schedule. The decode closure is [`decode_and_sort_block`]; this wrapper
/// still runs QC + monotonic-seq assignment + pack on the consumer thread
/// and skip-and-logs per-block decode errors.
///
/// Backpressure: scanner `depth` bounds decoded-but-unconsumed blocks, so
/// peak working set stays `O(window + batch + depth × block_size)` bitmaps.
pub(crate) struct PrefetchingBlockSource {
    chrom: Arc<str>,
    total_samples_for_ld: u32,
    qc: Arc<SampleSetVariantQcConfig>,
    allowlist: Option<Arc<HashSet<String>>>,
    dense_fast_path_on: bool,
    pack_gated: bool,
    scanner: Option<PrefetchingBlockScanner<SortedBlockVariants>>,
    current_block: IntoIter<PreparedVariant>,
    next_seq: usize,
    stats: ChromosomeStats,
}

impl PrefetchingBlockSource {
    /// `prefetch_depth` is clamped to >= 1. A value of 1 effectively runs
    /// one block ahead of the consumer; higher values queue more decoded
    /// blocks at the cost of memory.
    pub fn new(
        chrom: &str,
        blocks: &[&BlockMetadata],
        total_samples_for_ld: u32,
        qc: &SampleSetVariantQcConfig,
        allowlist: Option<&HashSet<String>>,
        prefetch_depth: usize,
        decode_width: usize,
        dense_fast_path_on: bool,
        pack_gated: bool,
    ) -> Self {
        // How many blocks the worker decodes concurrently. `0` => auto
        // (`min(rayon threads, DECODE_WIDTH_CAP)`); `1` reproduces the
        // serial single-thread baseline. Auto-size here: the scanner
        // rejects `decode_width` 0.
        let resolved_width = resolve_decode_width(decode_width);
        // The scanner collects a decode_width chunk before the first send.
        // Channel capacity must be at least that width, or decoded residency
        // exceeds the advertised depth.
        let depth = prefetch_depth.max(1).max(resolved_width);
        let owned_blocks: Vec<BlockMetadata> = blocks.iter().map(|b| (*b).clone()).collect();
        let chrom_arc: Arc<str> = Arc::from(chrom);
        let qc_arc = Arc::new(qc.clone());
        let allowlist_arc = allowlist.map(|set| Arc::new(set.clone()));

        let config = PrefetchConfig::try_new(depth, resolved_width, DecodeExecutor::SharedGlobal)
            .expect("resolved decode_width is never 0");
        let scanner = PrefetchingBlockScanner::spawn(owned_blocks, config, |block| {
            decode_and_sort_block(block).map_err(|err| err.to_string().into())
        });

        Self {
            chrom: chrom_arc,
            total_samples_for_ld,
            qc: qc_arc,
            allowlist: allowlist_arc,
            dense_fast_path_on,
            pack_gated,
            scanner: Some(scanner),
            current_block: Vec::new().into_iter(),
            next_seq: 0,
            stats: ChromosomeStats::default(),
        }
    }

    /// Pull the next decoded block off the scanner. Returns `false` when
    /// the plan is exhausted or the run was cancelled.
    fn advance_block(&mut self) -> bool {
        loop {
            let received = match self.scanner.as_mut() {
                Some(scanner) => scanner.recv(),
                None => return false,
            };
            match received {
                Err(_) => {
                    self.shutdown_scanner();
                    return false;
                }
                Ok(Some(Ok(variants))) => {
                    let allow = self.allowlist.as_deref();
                    let prepared = prepare_block_variants(
                        &mut self.next_seq,
                        &mut self.stats,
                        self.qc.as_ref(),
                        self.total_samples_for_ld,
                        allow,
                        self.dense_fast_path_on,
                        self.pack_gated,
                        variants,
                    );
                    self.current_block = prepared.into_iter();
                    return true;
                }
                Ok(Some(Err(err))) => {
                    log_decode_failure_str(&self.chrom, err.block_index, &err.message);
                    // continue: try the next message
                }
                Ok(None) => {
                    self.shutdown_scanner();
                    return false;
                }
            }
        }
    }

    fn shutdown_scanner(&mut self) {
        self.scanner.take();
    }
}

impl VariantSource for PrefetchingBlockSource {
    fn next_prepared(&mut self) -> Option<PreparedVariant> {
        if empiroar_core::cancel::is_cancelled() {
            self.shutdown_scanner();
            return None;
        }
        loop {
            if let Some(prepared) = self.current_block.next() {
                return Some(prepared);
            }
            if !self.advance_block() {
                return None;
            }
        }
    }

    fn stats(&self) -> ChromosomeStats {
        self.stats.clone()
    }
}

impl Drop for PrefetchingBlockSource {
    fn drop(&mut self) {
        // Dropping the scanner closes its receiver and joins the worker.
        self.shutdown_scanner();
    }
}

/// Upper bound on concurrent block decodes when `decode_width` is auto.
/// Bounds in-flight memory to ~`DECODE_WIDTH_CAP` decoded blocks
/// (~4096 variants each) regardless of how many threads the box has.
const DECODE_WIDTH_CAP: usize = 8;

/// Resolve the operator `decode_width` into a concrete concurrency width.
/// `0` => auto = `min(global rayon threads, DECODE_WIDTH_CAP)`; an explicit
/// value is used as-is (clamped to >= 1). Called on the consumer thread in
/// [`PrefetchingBlockSource::new`], so `current_num_threads` reflects the
/// global pool sized by `--threads`.
fn resolve_decode_width(decode_width: usize) -> usize {
    if decode_width == 0 {
        rayon::current_num_threads().clamp(1, DECODE_WIDTH_CAP)
    } else {
        decode_width
    }
}

// --- strategy-facing source builder ---

/// What the per-strategy `prune` method gets back: an owned
/// [`VariantSource`] sized to the strategy's chosen prefetch policy. The
/// box keeps the strategy code agnostic to which concrete source is in
/// play (synchronous vs prefetching).
pub(super) type StrategyVariantSource<'a> = Box<dyn VariantSource + 'a>;

/// Resolve a [`ChromContext::prefetch_depth`] of `0` into the strategy's
/// natural default and dispatch to the right concrete source.
///
/// Greedy strategy passes `auto_default = 1` (no prefetch — the outer
/// cross-chromosome `par_iter` already saturates cores).
/// Parallel two-phase passes `auto_default = 2` (one in flight, one
/// queued — overlaps decode with Phase 1 on idle cores).
pub(super) fn build_strategy_source<'a>(
    ctx: &'a ChromContext<'a>,
    auto_default: usize,
) -> StrategyVariantSource<'a> {
    let resolved = if ctx.prefetch_depth == 0 {
        auto_default
    } else {
        ctx.prefetch_depth
    };
    if resolved <= 1 {
        Box::new(BlockDecodingSource::new(
            ctx.chrom,
            ctx.blocks,
            ctx.total_samples_for_ld,
            ctx.qc,
            ctx.allowlist,
            ctx.dense_fast_path_on,
            ctx.pack_gated,
        ))
    } else {
        Box::new(PrefetchingBlockSource::new(
            ctx.chrom,
            ctx.blocks,
            ctx.total_samples_for_ld,
            ctx.qc,
            ctx.allowlist,
            resolved,
            ctx.decode_width,
            ctx.dense_fast_path_on,
            ctx.pack_gated,
        ))
    }
}

// --- shared helpers ---

/// Decode a single block and sort its variants by genome position. Used by
/// both the synchronous and prefetching sources to keep the per-block
/// pipeline identical.
fn decode_and_sort_block(
    block: &BlockMetadata,
) -> empiroar_genotype_io::genetic_entity_repo::GenericResult<SortedBlockVariants> {
    let decoded = ParquetGenotypeRepository::process_block_from_metadata(block)?;
    let mut variants: SortedBlockVariants = decoded
        .into_iter()
        .map(|g| (extract_position(&g.variant_id).unwrap_or(0), g))
        .collect();
    variants.sort_by_key(|(pos, _)| *pos);
    Ok(variants)
}

/// Apply allowlist + QC to a whole decoded block, assign monotonic seqs,
/// and build packed bit-planes for the dense fast path **in parallel**.
///
/// Centralised so the synchronous and prefetching sources cannot drift in
/// QC accounting. Two passes:
///
/// 1. **Sequential** allowlist + QC + seq assignment + stats. This pass is
///    cheap (a few `cardinality()` calls per variant) and must stay
///    ordered so `seq` is monotonic and `ChromosomeStats` counts are
///    deterministic.
/// 2. **Parallel** packing burst (rayon `par_iter_mut`). Packing a dense
///    variant at biobank scale costs ~1.3 ms (allocate + zero ~113 KB of
///    `Vec<u64>` planes, then scatter carrier bits). Doing this serially
///    on the consumer thread put ~66 s of packing on the critical path for
///    chr21 (measured) and *regressed* wall time despite the packed kernel
///    cutting per-pair CPU. Bursting the per-block packs across all cores
///    moves that cost off the serial path. Packing is a pure function of
///    `(genotype, total_samples)`, so parallelising it changes no output.
fn prepare_block_variants(
    next_seq: &mut usize,
    stats: &mut ChromosomeStats,
    qc: &SampleSetVariantQcConfig,
    total_samples_for_ld: u32,
    allowlist: Option<&HashSet<String>>,
    dense_fast_path_on: bool,
    pack_gated: bool,
    block: SortedBlockVariants,
) -> Vec<PreparedVariant> {
    // Pass 1: sequential QC + seq assignment (order-dependent, cheap).
    let mut prepared: Vec<PreparedVariant> = Vec::with_capacity(block.len());
    for (position, genotype) in block {
        // Counted *after* the allowlist gate, so `input` means "candidates
        // considered", not "rows this layout happened to decode". The
        // allowlist is a selection, not a QC filter, and how many non-candidate
        // rows share a block with a candidate is a planning artifact — letting
        // it reach the summary would make a pure performance change move a
        // reported statistic. This matches `decode_qc_pack_block_counted`,
        // which the window report, ICLD report, and this prune path count through.
        if let Some(allow) = allowlist {
            if !allow.contains(&genotype.variant_id) {
                continue;
            }
        }
        stats.input += 1;
        let (maf, aggs) = match evaluate_variant_qc_reindexed(qc, &genotype, total_samples_for_ld) {
            QcDecision::Pass { maf, aggs } => {
                stats.qc_pass += 1;
                (maf, aggs)
            }
            QcDecision::Fail => continue,
        };
        let seq = *next_seq;
        *next_seq += 1;
        prepared.push(PreparedVariant {
            genotype,
            position,
            maf,
            seq,
            aggs,
            // Filled in by the parallel packing pass below.
            planes: None,
            miss_bitset: None,
            carrier_idx: None,
        });
    }

    // Pass 2: parallel packing burst. By default ([`PackMode::All`]) we
    // pack EVERY QC-passing variant (three planes: het/alt/miss), not
    // just dense ones, because the fused has-missing kernel needs both
    // sides of a pair packed and, at WGS scale, has-missing pairs include
    // sparse variants too. The per-pair dispatch in
    // [`empiroar_core::roaring_bit_maps`] still keeps sparse no-missing pairs on
    // the croaring path (plane presence does not imply dense-ness);
    // see `both_dense` there.
    //
    // With [`PackMode::Gated`] (`pack_gated == true`) we pack a variant
    // only when a plane kernel could ever consume it — dense enough for
    // the no-missing 4-term path OR carrying any missing genotype.
    // Sparse missing-free variants are left unpacked (their pairs route
    // to croaring regardless), trading a small no-missing packing/memory
    // win for output-identical results. The two modes are identical on
    // any dataset where every variant is dense or has missingness.
    if dense_fast_path_on {
        prepared
            .par_iter_mut()
            .for_each(|pv| pack_one(pv, total_samples_for_ld, pack_gated));
        stats.dense_packed_variants +=
            prepared.iter().filter(|pv| pv.planes.is_some()).count() as u64;
        stats.miss_bitset_variants += prepared
            .iter()
            .filter(|pv| pv.miss_bitset.is_some())
            .count() as u64;
    }

    prepared
}

/// Build the dense-fast-path structures for one variant (packed planes +,
/// for sparse has-missing variants, the bitset-missing structures).
/// Caller has already confirmed the dense fast path is enabled. Pure
/// function of `(genotype, total_samples, pack_gated)`, so it is identical
/// whether invoked from the parallel packing burst
/// ([`prepare_block_variants`]) or serially per block
/// ([`decode_qc_pack_block`]).
fn pack_one(pv: &mut PreparedVariant, total_samples_for_ld: u32, pack_gated: bool) {
    // Pack EVERY variant in `All` mode; in `Gated` mode only those a plane
    // kernel could consume (dense enough OR carrying missingness).
    let do_pack = !pack_gated
        || crate::packed_dense::should_pack(pv.aggs.het_ct, pv.aggs.alt_ct, pv.aggs.miss_ct)
        || pv.aggs.miss_ct > 0;
    if do_pack {
        pv.planes = Some(Arc::new(pack(&pv.genotype, total_samples_for_ld)));
    }
    // Bitset-missing structures only for SPARSE has-missing variants (a
    // dense variant never takes the bitset path; see kernel routing docs).
    let is_sparse = pv.aggs.het_ct + pv.aggs.alt_ct < crate::packed_dense::DENSE_PACK_THRESHOLD;
    if is_sparse && crate::packed_dense::should_build_miss_bitset(pv.aggs.miss_ct) {
        pv.miss_bitset = pv.genotype.missings.to_bitset().map(Arc::new);
        pv.carrier_idx = Some(Arc::new(
            crate::packed_dense::CarrierIndices::from_genotype(&pv.genotype),
        ));
    }
}

/// Decode + sort + QC + (serially) pack ONE block into prepared variants,
/// also reporting the pre-QC decoded variant count.
///
/// Unlike [`prepare_block_variants`] this packs **serially** (no inner
/// `par_iter_mut`), so the caller can run it across many blocks in parallel
/// (the tiling resident-window decode) without nested-parallelism
/// contention. QC-failing and allowlist-filtered variants are dropped; the
/// returned `seq` is a block-local index (the tiling slice scan uses local
/// positions, not `seq`). Returns `(pre_qc_count, variants)` — the pre-QC
/// count (variants read and sorted before allowlist/QC filtering, which the
/// window reporter uses to surface how many a `--min-mac`/`--min-maf` filter
/// removed) plus the QC-passing prepared variants in position order — or a
/// decode error for the caller to log and skip.
pub(crate) fn decode_qc_pack_block_counted(
    block: &BlockMetadata,
    qc: &SampleSetVariantQcConfig,
    total_samples_for_ld: u32,
    allowlist: Option<&HashSet<String>>,
    dense_fast_path_on: bool,
    pack_gated: bool,
) -> empiroar_genotype_io::genetic_entity_repo::GenericResult<(usize, Vec<PreparedVariant>)> {
    let block_variants = decode_and_sort_block(block)?;
    // Pre-QC count: variants resident in the block before allowlist/QC
    // filtering. An allowlisted run counts only allowlisted variants as
    // input, since a non-allowlisted variant never enters the analysis.
    let input = match allowlist {
        Some(allow) => block_variants
            .iter()
            .filter(|(_, genotype)| allow.contains(&genotype.variant_id))
            .count(),
        None => block_variants.len(),
    };
    let mut prepared: Vec<PreparedVariant> = Vec::with_capacity(block_variants.len());
    for (position, genotype) in block_variants {
        if let Some(allow) = allowlist {
            if !allow.contains(&genotype.variant_id) {
                continue;
            }
        }
        let (maf, aggs) = match evaluate_variant_qc_reindexed(qc, &genotype, total_samples_for_ld) {
            QcDecision::Pass { maf, aggs } => (maf, aggs),
            QcDecision::Fail => continue,
        };
        let seq = prepared.len();
        let mut pv = PreparedVariant {
            genotype,
            position,
            maf,
            seq,
            aggs,
            planes: None,
            miss_bitset: None,
            carrier_idx: None,
        };
        if dense_fast_path_on {
            pack_one(&mut pv, total_samples_for_ld, pack_gated);
        }
        prepared.push(pv);
    }
    Ok((input, prepared))
}

/// Parallel decode of blocks `[lo..hi)` with log-and-skip-on-error.
///
/// Shared by the tiling resident-window decode, approx-mis wave decode,
/// and the LD reporter's wave interior decode. Each engine keeps its own
/// halo/eviction/readiness policy around this primitive.
pub(crate) fn decode_block_range(
    chrom: &str,
    blocks: &[&BlockMetadata],
    lo: usize,
    hi: usize,
    qc: &SampleSetVariantQcConfig,
    total_samples_for_ld: u32,
    allowlist: Option<&HashSet<String>>,
    dense_fast_path_on: bool,
    pack_gated: bool,
) -> Vec<Vec<PreparedVariant>> {
    decode_block_range_counted(
        chrom,
        blocks,
        lo,
        hi,
        qc,
        total_samples_for_ld,
        allowlist,
        dense_fast_path_on,
        pack_gated,
    )
    .into_iter()
    .map(|(_input, prepared)| prepared)
    .collect()
}

/// [`decode_block_range`] that also reports each block's pre-QC decoded
/// variant count. The window reporter sums these to report the per-chromosome
/// input variant count alongside `qc_pass`. A block that fails to decode
/// contributes zero input and an empty variant list (log-and-skip preserved).
pub(crate) fn decode_block_range_counted(
    chrom: &str,
    blocks: &[&BlockMetadata],
    lo: usize,
    hi: usize,
    qc: &SampleSetVariantQcConfig,
    total_samples_for_ld: u32,
    allowlist: Option<&HashSet<String>>,
    dense_fast_path_on: bool,
    pack_gated: bool,
) -> Vec<(usize, Vec<PreparedVariant>)> {
    (lo..hi)
        .into_par_iter()
        .map(|b| {
            decode_qc_pack_block_counted(
                blocks[b],
                qc,
                total_samples_for_ld,
                allowlist,
                dense_fast_path_on,
                pack_gated,
            )
            .unwrap_or_else(|e| {
                log_decode_failure(chrom, b, &e);
                (0, Vec::new())
            })
        })
        .collect()
}

fn log_decode_failure(chrom: &str, block_index: usize, err: &dyn std::fmt::Display) {
    log::error!(
        "ld-prune: decode block {} on chromosome {} failed: {} (skipping block)",
        block_index,
        chrom,
        err
    );
}

fn is_cancellation_error(err: &(dyn std::error::Error + 'static)) -> bool {
    err.downcast_ref::<empiroar_core::cancel::Cancelled>()
        .is_some()
        || empiroar_core::cancel::is_cancelled_message(&err.to_string())
}

fn log_decode_failure_str(chrom: &str, block_index: usize, err: &str) {
    log_decode_failure(chrom, block_index, &err);
}

#[cfg(test)]
mod tests {
    //! Unit coverage for the prefetching wrapper: skip-on-failure, Drop
    //! joins the scanner worker, cancel, and backpressure. Equality vs
    //! the synchronous source on real parquet data is covered by the
    //! integration test `prefetching_source_matches_block_source_on_fixture`
    //! in [crates/empiroar-ld/tests/ld_prune_test.rs](../../../tests/ld_prune_test.rs).

    use super::*;
    use empiroar_genotype_io::genetic_entity_repo::{
        BlockMetadata, RowGroupMetadataWithPosition, RowGroupWithOffset,
    };
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// The cancel flag is process-global. Re-exec this test in a child so
    /// `--ignored` cannot set the flag in the shared harness. A child that
    /// runs zero tests is a failure.
    fn reexec_cancel_child(test_name: &str, child_env: &str) {
        if std::env::var_os(child_env).is_some() {
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", test_name, "--nocapture", "--test-threads=1"])
            .env(child_env, "1")
            .output()
            .expect("run isolated cancel child");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed") && !stdout.contains("0 passed"),
            "isolated child {test_name} failed\nstdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn synthetic_block_with_missing_file(block_index: usize) -> BlockMetadata {
        // Build a minimum-viable BlockMetadata pointing at a parquet file
        // that does not exist; `process_block_from_metadata` will fail
        // when the worker tries to open it.
        let row_group_meta = RowGroupMetadataWithPosition {
            file_path: "missing.parquet".to_string(),
            row_group_index: 0,
            estimated_variant_count: 1,
            stored_row_count: 1,
            min_position: 0,
            max_position: 0,
            chromosome: "chr1".to_string(),
            cached_sample_filter: None,
            decode_scope: None,
            row_filter_ids: None,
            store: None,
            base_path: PathBuf::from("/nonexistent/ld_prune_prefetch_test"),
            parquet_metadata: None,
        };
        BlockMetadata {
            row_groups: vec![RowGroupWithOffset {
                metadata: row_group_meta,
                start_offset: 0,
                variant_count: 1,
            }],
            block_index,
            total_variants: 1,
            global_start_snp: 0,
            global_end_snp: 1,
            chromosome: "chr1".to_string(),
        }
    }

    #[test]
    fn prefetching_source_skips_blocks_that_fail_to_decode() {
        // All blocks point at a missing file -> all decodes fail -> the
        // source yields no variants but does not panic. Stats reflect zero
        // input/qc_pass because nothing was decoded.
        let blocks = vec![
            synthetic_block_with_missing_file(0),
            synthetic_block_with_missing_file(1),
        ];
        let block_refs: Vec<&BlockMetadata> = blocks.iter().collect();
        let qc = SampleSetVariantQcConfig::default();
        let mut src =
            PrefetchingBlockSource::new("chr1", &block_refs, 100, &qc, None, 2, 2, false, false);
        assert!(src.next_prepared().is_none());
        let stats = src.stats();
        assert_eq!(stats.input, 0, "no variants ever decoded");
        assert_eq!(stats.qc_pass, 0);
    }

    #[test]
    fn dropping_prefetching_source_joins_worker_quickly() {
        // Build a source over many failing blocks (cheap to "decode" — the
        // worker just produces error items) and immediately drop without
        // consuming. Drop must complete promptly (no orphan thread).
        let blocks: Vec<BlockMetadata> = (0..32).map(synthetic_block_with_missing_file).collect();
        let block_refs: Vec<&BlockMetadata> = blocks.iter().collect();
        let qc = SampleSetVariantQcConfig::default();
        let src =
            PrefetchingBlockSource::new("chr1", &block_refs, 100, &qc, None, 4, 4, false, false);
        let started = Instant::now();
        drop(src);
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "Drop took {elapsed:?}; worker likely did not exit promptly"
        );
    }

    #[test]
    fn prefetch_receive_observes_cancellation_before_blocking() {
        const CHILD: &str = "EMPIROAR_LD_PREFETCH_CANCEL_CHILD";
        reexec_cancel_child(
            "ld_prune::source::tests::prefetch_receive_observes_cancellation_before_blocking",
            CHILD,
        );
        if std::env::var_os(CHILD).is_none() {
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                empiroar_core::cancel::reset_cancel();
            }
        }
        let _reset = Reset;
        let blocks = vec![
            synthetic_block_with_missing_file(0),
            synthetic_block_with_missing_file(1),
        ];
        let block_refs: Vec<&BlockMetadata> = blocks.iter().collect();
        let qc = SampleSetVariantQcConfig::default();
        let mut src =
            PrefetchingBlockSource::new("chr1", &block_refs, 100, &qc, None, 2, 2, false, false);
        empiroar_core::cancel::request_cancel();
        let started = Instant::now();
        assert!(
            src.next_prepared().is_none(),
            "cancellation must prevent a blocking receive"
        );
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "receive did not check cancellation before blocking"
        );
    }

    #[test]
    fn backpressured_prefetch_sender_exits_after_receiver_is_dropped() {
        // Small scanner depth, many failing blocks: the worker fills the
        // channel and blocks on send. Dropping the wrapper must close the
        // scanner and join promptly.
        let blocks: Vec<BlockMetadata> = (0..32).map(synthetic_block_with_missing_file).collect();
        let block_refs: Vec<&BlockMetadata> = blocks.iter().collect();
        let qc = SampleSetVariantQcConfig::default();
        let src =
            PrefetchingBlockSource::new("chr1", &block_refs, 100, &qc, None, 2, 2, false, false);
        let started = Instant::now();
        drop(src);
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "Drop took {elapsed:?}; backpressured worker likely did not exit"
        );
    }

    #[test]
    fn synchronous_source_stops_after_canonical_cancellation_error() {
        let blocks: Vec<BlockMetadata> = (0..3).map(synthetic_block_with_missing_file).collect();
        let block_refs: Vec<&BlockMetadata> = blocks.iter().collect();
        let qc = SampleSetVariantQcConfig::default();
        let mut source =
            BlockDecodingSource::new("chr1", &block_refs, 100, &qc, None, false, false);
        let decode_calls = AtomicUsize::new(0);

        let advanced = source.advance_block_with(|_| {
            decode_calls.fetch_add(1, Ordering::Relaxed);
            Err(Box::new(empiroar_core::cancel::Cancelled))
        });

        assert!(!advanced);
        assert_eq!(decode_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            source.next_block_idx,
            block_refs.len(),
            "cancellation makes the source terminal"
        );
    }

    #[test]
    fn synchronous_source_still_skips_generic_decode_errors() {
        let blocks: Vec<BlockMetadata> = (0..2).map(synthetic_block_with_missing_file).collect();
        let block_refs: Vec<&BlockMetadata> = blocks.iter().collect();
        let qc = SampleSetVariantQcConfig::default();
        let mut source =
            BlockDecodingSource::new("chr1", &block_refs, 100, &qc, None, false, false);
        let decode_calls = AtomicUsize::new(0);

        let advanced = source.advance_block_with(|_| {
            let call = decode_calls.fetch_add(1, Ordering::Relaxed);
            if call == 0 {
                Err("malformed block".into())
            } else {
                Ok(Vec::new())
            }
        });

        assert!(advanced);
        assert_eq!(decode_calls.load(Ordering::Relaxed), 2);
    }
}
