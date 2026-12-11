//! Bounded-memory KING stripe engine.
//!
//! Resident genotypes are classified once. Each stripe holds a slice of the
//! packed lower triangle (`KingCountsU32`, 20 bytes per pair), scores every
//! dense word into registers, applies sparse residuals for that slice, emits,
//! and reuses the buffer. One stripe that covers `[1, n)` matches the old
//! full-triangle result.

use rayon::prelude::*;

use empiroar_core::genetic_utils::ETXRoaringGenotype;

use crate::king::counts32::{KingCountsU32, KING_COUNTS_U32_BYTES};
use crate::king::entities::{pair_passes_restriction, KingError, KingTableRow, PairRestriction};
use crate::king::output::{passes_table_filter, KingPartFile, KingTableWriter};
use crate::king::simd::accumulate_row_simd_u32;
use crate::king::sparse_scan::{apply_sparse_rows, ClassifiedGenotypes};
use crate::king::triangle::stripe_pair_len;

/// Rows per rayon task. Fat enough that task overhead is noise; small enough
/// that a task's stripe writes stay in cache beside the column tile.
pub(crate) const STRIPE_ROW_TILE: usize = 32;

/// Column-tile genotype working set. Two `u64` planes times
/// `words_per_sample` times `n_cols` is kept near this so a tile's sample
/// rows fit in an 8 MiB L2 (four 2 MiB instances on the Xeon this was sized
/// for) with room for the row's own words and the stripe writes.
pub(crate) const STRIPE_COL_TILE_BYTES: usize = 2 * 1024 * 1024;

/// Table rows written per part-file batch.
const EMIT_BATCH: usize = 250_000;

/// Pairs per in-memory emit band.
const EMIT_PAIRS: usize = 250_000;

/// Bytes in one packed pair record. The planner uses this, not the legacy
/// 40-byte `KingCounts`.
pub(crate) const STRIPE_RECORD_BYTES: usize = KING_COUNTS_U32_BYTES;

/// Bytes of one cutoff edge `(u32, u32)`. Counted against `--king-memory-mib`.
pub(crate) const EDGE_RECORD_BYTES: usize = 8;

/// Where a retained pair goes. Table and cutoff are independent: a cutoff
/// below the table filter still needs the pair as an edge, and a pair at the
/// table filter is not an edge when kinship is not strictly above the cutoff.
#[derive(Clone, Copy)]
pub(crate) struct EmitPolicy {
    /// `kinship >= floor` rows are appended to the collected vec. `retain_rows`
    /// only. A cutoff does not set this.
    pub collect_rows: bool,
    /// Keep `(i, j)` when `kinship > cutoff`. `None` collects no edges.
    pub edge_cutoff: Option<f64>,
    /// Bytes left for edges after resident genotypes and one pair-row.
    /// Ignored when `edge_cutoff` is `None`.
    pub edge_budget_bytes: usize,
    /// Drop a streamed table row whose kinship is below this. `None` keeps
    /// every row the floor already kept. NaN stays, matching the table writer.
    pub table_filter: Option<f64>,
}

impl EmitPolicy {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn collect_only() -> Self {
        Self {
            collect_rows: true,
            edge_cutoff: None,
            edge_budget_bytes: 0,
            table_filter: None,
        }
    }
}

/// How a stripe's retained pairs leave the engine.
///
/// [`EmitPolicy`] rides along rather than as a fourth variant: table streaming
/// and cutoff edges are independent, and a cutoff would force `Collect`.
pub(crate) enum StripeEmit<'a> {
    /// Collect `kinship >= floor` rows (NaN dropped when `floor` is finite).
    Collect { policy: EmitPolicy },
    /// Write part files. `part` indexes run across stripes, not restart at 0.
    Parts {
        dir: &'a str,
        sample_ids: &'a [String],
        report_counts: bool,
        restriction: PairRestriction,
        policy: EmitPolicy,
    },
    /// Push retained batches into a writer that is not a local part directory.
    ///
    /// Object-store destinations have no streaming file API, so the writer
    /// holds encoded batches until the caller finishes it. Rows are not also
    /// returned unless the caller asked to collect them.
    Writer {
        writer: &'a mut KingTableWriter,
        sample_ids: &'a [String],
        restriction: PairRestriction,
        policy: EmitPolicy,
    },
}

/// Result of one stripe scan.
#[derive(Debug)]
pub(crate) struct StripeEngineOutput {
    /// Empty unless [`EmitPolicy::collect_rows`] was set.
    pub rows: Vec<KingTableRow>,
    /// Cutoff edges `(i, j)` with `i > j`, `kinship > cutoff`. Empty when no
    /// cutoff was requested. Not counted in `retained`.
    pub edges: Vec<(u32, u32)>,
    pub retained: usize,
    pub stripes: usize,
    pub n_dense: usize,
    pub n_sparse: usize,
    pub resident_bytes: usize,
}

/// Largest `row_hi` such that the stripe `[row_lo, row_hi)` fits in
/// `stripe_budget_bytes`. `row_hi > row_lo` when at least one row fits.
///
/// Row `i` needs `i * 20` bytes. The last row of `n = 444_000` is about 8.9 MB.
pub(crate) fn plan_stripe_end(
    n: usize,
    row_lo: usize,
    stripe_budget_bytes: usize,
) -> Result<usize, KingError> {
    if row_lo >= n {
        return Ok(row_lo);
    }
    let one = one_row_bytes(row_lo);
    if stripe_budget_bytes < one || one == 0 {
        return Err(stripe_budget_error(n, 0, one, stripe_budget_bytes));
    }
    let mut bytes = 0usize;
    let mut row_hi = row_lo;
    while row_hi < n {
        let row_bytes = one_row_bytes(row_hi);
        let Some(next) = bytes.checked_add(row_bytes) else {
            break;
        };
        if next > stripe_budget_bytes {
            break;
        }
        bytes = next;
        row_hi += 1;
    }
    if row_hi == row_lo {
        return Err(stripe_budget_error(
            n,
            0,
            one_row_bytes(row_lo),
            stripe_budget_bytes,
        ));
    }
    Ok(row_hi)
}

/// Bytes for pair-row `i` (`j = 0..i`).
#[inline]
pub(crate) fn one_row_bytes(i: usize) -> usize {
    i.saturating_mul(STRIPE_RECORD_BYTES)
}

/// Bytes of the last pair-row, the minimum stripe that can finish `n` samples.
#[inline]
pub(crate) fn min_stripe_row_bytes(n: usize) -> usize {
    one_row_bytes(n.saturating_sub(1))
}

/// True when resident genotypes plus one last pair-row exceed `memory_budget_bytes`.
#[inline]
pub(crate) fn resident_exceeds_budget(
    resident_bytes: usize,
    n: usize,
    memory_budget_bytes: usize,
) -> bool {
    resident_bytes.saturating_add(min_stripe_row_bytes(n)) > memory_budget_bytes
}

fn stripe_budget_error(
    n: usize,
    dense_variants: usize,
    need_bytes: usize,
    budget_bytes: usize,
) -> KingError {
    KingError::MemoryBudgetTooSmall {
        n,
        dense_variants,
        need_bytes,
        budget_bytes,
    }
}

/// Leave the dense planes, sparse postings and per-sample margins resident
/// while the rest of the budget is reused for successive pair stripes.
pub(crate) fn resident_genotype_bytes(classified: &ClassifiedGenotypes) -> usize {
    dense_matrix_bytes(classified.n, classified.n_dense()).saturating_add(classified.sparse_bytes())
}

/// Two bit-planes, 8 bytes per word, `words_per_sample = ceil(m / 64)`.
pub(crate) fn dense_matrix_bytes(n: usize, m_dense: usize) -> usize {
    if m_dense == 0 || n == 0 {
        return 0;
    }
    let words_per_sample = m_dense.div_ceil(64);
    n.saturating_mul(words_per_sample)
        .saturating_mul(2)
        .saturating_mul(std::mem::size_of::<u64>())
}

/// Classify `variants` once and scan. Roaring bitmaps are dropped with the
/// input slice; only the classified resident set is retained.
#[cfg_attr(not(feature = "king-bench"), allow(dead_code))] // king-bench and tests; run.rs streams via scan_stripes_classified
pub(crate) fn scan_stripes(
    variants: &[ETXRoaringGenotype],
    n: usize,
    floor: f64,
    memory_budget_bytes: usize,
    emit: StripeEmit<'_>,
) -> Result<StripeEngineOutput, KingError> {
    if n < 2 {
        return Ok(empty_output());
    }
    if variants.is_empty() {
        return Err(KingError::NoVariantsAfterFilter);
    }
    let mut classified = ClassifiedGenotypes::new(n);
    classified.ingest(variants)?;
    scan_stripes_classified(&classified, floor, memory_budget_bytes, emit)
}

/// Scan genotypes already classified by [`ClassifiedGenotypes::ingest`].
pub(crate) fn scan_stripes_classified(
    classified: &ClassifiedGenotypes,
    floor: f64,
    memory_budget_bytes: usize,
    emit: StripeEmit<'_>,
) -> Result<StripeEngineOutput, KingError> {
    let n = classified.n;
    if n < 2 {
        return Ok(empty_output());
    }
    let resident = resident_genotype_bytes(classified);
    let one_row = min_stripe_row_bytes(n);
    if resident_exceeds_budget(resident, n, memory_budget_bytes) {
        return Err(KingError::MemoryBudgetTooSmall {
            n,
            dense_variants: classified.n_dense(),
            need_bytes: resident.saturating_add(one_row),
            budget_bytes: memory_budget_bytes,
        });
    }
    let stripe_budget = memory_budget_bytes.saturating_sub(resident);
    let mut stripe = Stripe::new();
    let mut sink = EmitSink::new(emit);
    let mut row_lo = 1usize;
    let mut stripes = 0usize;
    while row_lo < n {
        let row_hi = plan_stripe_end(n, row_lo, stripe_budget)?;
        stripe.resize(row_lo, row_hi);
        score_dense_stripe(classified, &mut stripe);
        score_sparse_stripe(classified, &mut stripe);
        sink.emit(classified, floor, &stripe)?;
        stripes += 1;
        row_lo = row_hi;
    }
    let (rows, edges, retained) = sink.finish()?;
    Ok(StripeEngineOutput {
        rows,
        edges,
        retained,
        stripes,
        n_dense: classified.n_dense(),
        n_sparse: classified.n_sparse(),
        resident_bytes: resident,
    })
}

fn empty_output() -> StripeEngineOutput {
    StripeEngineOutput {
        rows: Vec::new(),
        edges: Vec::new(),
        retained: 0,
        stripes: 0,
        n_dense: 0,
        n_sparse: 0,
        resident_bytes: 0,
    }
}

struct Stripe {
    row_lo: usize,
    row_hi: usize,
    counts: Vec<KingCountsU32>,
}

impl Stripe {
    fn new() -> Self {
        Self {
            row_lo: 1,
            row_hi: 1,
            counts: Vec::new(),
        }
    }

    /// Reuse the allocation. A smaller next stripe clears in place; a larger
    /// one grows. The buffer is not freed between stripes.
    fn resize(&mut self, row_lo: usize, row_hi: usize) {
        let len = stripe_pair_len(row_lo, row_hi);
        if self.counts.len() < len {
            self.counts.resize(len, KingCountsU32::default());
        }
        self.counts[..len].fill(KingCountsU32::default());
        self.counts.truncate(len);
        self.row_lo = row_lo;
        self.row_hi = row_hi;
    }
}

/// Columns whose genotype rows stay near [`STRIPE_COL_TILE_BYTES`].
fn column_tile_width(words_per_sample: usize) -> usize {
    let row_bytes = words_per_sample
        .saturating_mul(2)
        .saturating_mul(std::mem::size_of::<u64>())
        .max(1);
    (STRIPE_COL_TILE_BYTES / row_bytes).max(1)
}

/// Dense pass: each pair accumulates across every dense word in registers and
/// is written once. Tiles are disjoint, so the writes need no atomics.
fn score_dense_stripe(classified: &ClassifiedGenotypes, stripe: &mut Stripe) {
    let Some(block) = classified.dense.as_ref() else {
        return;
    };
    if block.n_variants == 0 || stripe.row_lo == stripe.row_hi {
        return;
    }
    let row_lo = stripe.row_lo;
    let row_hi = stripe.row_hi;
    let col_tile = column_tile_width(block.words_per_sample);
    let n_row_tiles = (row_hi - row_lo).div_ceil(STRIPE_ROW_TILE);
    let n_col_tiles = row_hi.div_ceil(col_tile).max(1);

    // Split the stripe into per-row slices, then into row tiles. A row is
    // owned by one tile; column tiles inside a row are disjoint.
    let mut rows: Vec<&mut [KingCountsU32]> = Vec::with_capacity(row_hi - row_lo);
    let mut rest = stripe.counts.as_mut_slice();
    for i in row_lo..row_hi {
        let (row, next) = rest.split_at_mut(i);
        rows.push(row);
        rest = next;
    }
    debug_assert!(rest.is_empty());

    let mut tiles: Vec<&mut [&mut [KingCountsU32]]> = Vec::with_capacity(n_row_tiles);
    let mut rest = rows.as_mut_slice();
    while !rest.is_empty() {
        let take = STRIPE_ROW_TILE.min(rest.len());
        let (tile, next) = rest.split_at_mut(take);
        tiles.push(tile);
        rest = next;
    }

    tiles.par_iter_mut().enumerate().for_each(|(t, tile)| {
        let tile_lo = row_lo + t * STRIPE_ROW_TILE;
        for (r, row) in tile.iter_mut().enumerate() {
            let i = tile_lo + r;
            for c in 0..n_col_tiles {
                let j_lo = c * col_tile;
                if j_lo >= i {
                    break;
                }
                let j_hi = (j_lo + col_tile).min(i);
                accumulate_row_simd_u32(block, i, j_lo, j_hi, &mut row[j_lo..j_hi]);
            }
        }
    });
}

/// Sparse residuals for this stripe. Rows are split across threads; each
/// thread writes only the rows it owns.
fn score_sparse_stripe(classified: &ClassifiedGenotypes, stripe: &mut Stripe) {
    if !classified.has_pair_events() {
        return;
    }
    let row_lo = stripe.row_lo;
    let row_hi = stripe.row_hi;
    if row_lo >= row_hi {
        return;
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(row_hi - row_lo);
    let mut rows: Vec<&mut [KingCountsU32]> = Vec::with_capacity(row_hi - row_lo);
    let mut rest = stripe.counts.as_mut_slice();
    for i in row_lo..row_hi {
        let (row, next) = rest.split_at_mut(i);
        rows.push(row);
        rest = next;
    }
    if threads <= 1 {
        apply_sparse_rows(classified, row_lo, &mut rows);
        return;
    }
    let chunk = (row_hi - row_lo).div_ceil(threads);
    let mut groups: Vec<(usize, &mut [&mut [KingCountsU32]])> = Vec::with_capacity(threads);
    let mut rest = rows.as_mut_slice();
    let mut start = row_lo;
    while !rest.is_empty() {
        let take = chunk.min(rest.len());
        let (group, next) = rest.split_at_mut(take);
        groups.push((start, group));
        start += take;
        rest = next;
    }
    groups.par_iter_mut().for_each(|(start, group)| {
        apply_sparse_rows(classified, *start, group);
    });
}

struct EmitSink<'a> {
    emit: StripeEmit<'a>,
    collected: Vec<KingTableRow>,
    edges: EdgeBudget,
    retained: usize,
    next_part: usize,
}

impl<'a> EmitSink<'a> {
    fn new(emit: StripeEmit<'a>) -> Self {
        let edge_budget = match &emit {
            StripeEmit::Collect { policy }
            | StripeEmit::Parts { policy, .. }
            | StripeEmit::Writer { policy, .. } => EdgeBudget::from_policy(policy),
        };
        Self {
            emit,
            collected: Vec::new(),
            edges: edge_budget,
            retained: 0,
            next_part: 0,
        }
    }

    fn emit(
        &mut self,
        classified: &ClassifiedGenotypes,
        floor: f64,
        stripe: &Stripe,
    ) -> Result<(), KingError> {
        match &self.emit {
            StripeEmit::Collect { policy } => {
                let policy = *policy;
                let n = classified.n;
                let pairs = fold_stripe(
                    classified,
                    floor,
                    stripe,
                    0,
                    stripe.counts.len(),
                    policy.collect_rows,
                );
                self.retained += pairs.len();
                self.edges.push_pairs(n, &pairs)?;
                if policy.collect_rows {
                    self.collected.extend(folded_rows(pairs));
                }
                Ok(())
            }
            StripeEmit::Writer {
                sample_ids,
                restriction,
                policy,
                ..
            } => {
                let table_filter = policy.table_filter;
                let pairs = fold_stripe(classified, floor, stripe, 0, stripe.counts.len(), true);
                let sample_ids = *sample_ids;
                let restriction = *restriction;
                self.edges.push_pairs(classified.n, &pairs)?;
                let rows = folded_rows(pairs);
                let StripeEmit::Writer { writer, .. } = &mut self.emit else {
                    unreachable!("matched Writer");
                };
                push_writer_rows(
                    writer,
                    &rows,
                    sample_ids,
                    restriction,
                    table_filter,
                    &mut self.retained,
                )?;
                Ok(())
            }
            StripeEmit::Parts {
                dir,
                sample_ids,
                report_counts,
                restriction,
                policy,
            } => {
                let bands = stripe_bands(stripe, EMIT_PAIRS);
                let threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(bands.len().max(1));
                let mut groups: Vec<Vec<(usize, usize)>> = Vec::with_capacity(threads);
                let mut start = 0usize;
                for t in 0..threads {
                    let end = start + (bands.len() - start) / (threads - t);
                    groups.push(bands[start..end].to_vec());
                    start = end;
                }
                let part0 = self.next_part;
                self.next_part += groups.len();
                let table_filter = policy.table_filter;
                let counts: Result<Vec<(usize, Vec<(u32, u32)>)>, KingError> = groups
                    .par_iter()
                    .enumerate()
                    .map(|(k, group)| {
                        write_part_group(
                            classified,
                            floor,
                            stripe,
                            dir,
                            part0 + k,
                            group,
                            sample_ids,
                            *report_counts,
                            *restriction,
                            table_filter,
                            policy.edge_cutoff,
                        )
                    })
                    .collect();
                for (written, edges) in counts? {
                    self.retained += written;
                    self.edges.push_edges(classified.n, &edges)?;
                }
                Ok(())
            }
        }
    }

    fn finish(self) -> Result<(Vec<KingTableRow>, Vec<(u32, u32)>, usize), KingError> {
        Ok((self.collected, self.edges.into_edges(), self.retained))
    }
}

/// Cutoff edges counted against the remainder of `--king-memory-mib`.
///
/// Growth is refused before the vec reserves the next edge, so an over-large
/// graph is a named error rather than an allocator kill.
struct EdgeBudget {
    cutoff: Option<f64>,
    budget_bytes: usize,
    edges: Vec<(u32, u32)>,
}

impl EdgeBudget {
    fn from_policy(policy: &EmitPolicy) -> Self {
        Self {
            cutoff: policy.edge_cutoff,
            budget_bytes: policy.edge_budget_bytes,
            edges: Vec::new(),
        }
    }

    fn push_pairs(&mut self, n: usize, pairs: &[FoldedPair]) -> Result<(), KingError> {
        let Some(cutoff) = self.cutoff else {
            return Ok(());
        };
        for pair in pairs {
            if pair.kinship > cutoff {
                self.push_one(n, pair.i, pair.j)?;
            }
        }
        Ok(())
    }

    fn push_edges(&mut self, n: usize, edges: &[(u32, u32)]) -> Result<(), KingError> {
        if self.cutoff.is_none() {
            return Ok(());
        }
        for &(i, j) in edges {
            self.push_one(n, i as usize, j as usize)?;
        }
        Ok(())
    }

    fn push_one(&mut self, n: usize, i: usize, j: usize) -> Result<(), KingError> {
        let next = self.edges.len().saturating_add(1);
        let need = next.saturating_mul(EDGE_RECORD_BYTES);
        if need > self.budget_bytes {
            return Err(KingError::EdgeBudgetExceeded {
                n,
                edges: next,
                need_bytes: need,
                budget_bytes: self.budget_bytes,
            });
        }
        self.edges.push((i as u32, j as u32));
        Ok(())
    }

    fn into_edges(self) -> Vec<(u32, u32)> {
        self.edges
    }
}

fn stripe_bands(stripe: &Stripe, max_pairs: usize) -> Vec<(usize, usize)> {
    let mut bands = Vec::new();
    let mut cursor = 0usize;
    let total = stripe.counts.len();
    while cursor < total {
        let mut end = cursor;
        let mut i = stripe.row_lo + bands_rows_before(stripe, cursor);
        while end < total {
            let row_len = i;
            if end > cursor && end + row_len - cursor > max_pairs {
                break;
            }
            end += row_len;
            i += 1;
            if end == cursor {
                break;
            }
        }
        if end == cursor {
            // A single row wider than `max_pairs` is its own band.
            end = (cursor + i).min(total);
        }
        bands.push((cursor, end));
        cursor = end;
    }
    bands
}

fn bands_rows_before(stripe: &Stripe, offset: usize) -> usize {
    let mut seen = 0usize;
    let mut i = stripe.row_lo;
    while seen < offset && i < stripe.row_hi {
        seen += i;
        i += 1;
    }
    i - stripe.row_lo
}

fn write_part_group(
    classified: &ClassifiedGenotypes,
    floor: f64,
    stripe: &Stripe,
    dir: &str,
    part: usize,
    bands: &[(usize, usize)],
    sample_ids: &[String],
    report_counts: bool,
    restriction: PairRestriction,
    table_filter: Option<f64>,
    edge_cutoff: Option<f64>,
) -> Result<(usize, Vec<(u32, u32)>), KingError> {
    let mut file = KingPartFile::create(dir, part, report_counts)?;
    let mut written = 0usize;
    let mut edges = Vec::new();
    for &(lo, hi) in bands {
        // Materialize only rows the table keeps. A cutoff below the table
        // filter still records the edge from the kinship already computed.
        let mut pairs = fold_stripe(classified, floor, stripe, lo, hi, true);
        if restriction != PairRestriction::All {
            pairs.retain(|r| {
                pair_passes_restriction(restriction, &sample_ids[r.i], &sample_ids[r.j])
            });
        }
        if let Some(cutoff) = edge_cutoff {
            for pair in &pairs {
                if pair.kinship > cutoff {
                    edges.push((pair.i as u32, pair.j as u32));
                }
            }
        }
        if let Some(min_k) = table_filter {
            pairs.retain(|r| passes_table_filter(r.kinship, Some(min_k)));
        }
        let rows = folded_rows(pairs);
        written += rows.len();
        let mut offset = 0usize;
        while offset < rows.len() {
            let end = (offset + EMIT_BATCH).min(rows.len());
            file.push(&rows[offset..end], sample_ids)?;
            offset = end;
        }
    }
    file.finish()?;
    Ok((written, edges))
}

fn push_writer_rows(
    writer: &mut KingTableWriter,
    rows: &[KingTableRow],
    sample_ids: &[String],
    restriction: PairRestriction,
    table_filter: Option<f64>,
    retained: &mut usize,
) -> Result<(), KingError> {
    let kept: Vec<KingTableRow> = rows
        .iter()
        .filter(|r| {
            pair_passes_restriction(restriction, &sample_ids[r.i], &sample_ids[r.j])
                && passes_table_filter(r.counts.kinship(), table_filter)
        })
        .cloned()
        .collect();
    *retained += kept.len();
    let mut offset = 0usize;
    while offset < kept.len() {
        let end = (offset + EMIT_BATCH).min(kept.len());
        writer.push(&kept[offset..end], sample_ids)?;
        offset = end;
    }
    Ok(())
}

/// One floor-passing pair. `row` is present only when the caller needs the
/// table (or `retain_rows`). A cutoff-only pair keeps the index and the
/// kinship already computed for the floor gate.
struct FoldedPair {
    i: usize,
    j: usize,
    kinship: f64,
    row: Option<KingTableRow>,
}

/// Fold stripe slots `[offset_lo, offset_hi)` into floor-passing pairs.
///
/// A finite floor excludes NaN and -inf. The same restored counts determine
/// the filter decision and the optional table row.
fn fold_stripe(
    classified: &ClassifiedGenotypes,
    floor: f64,
    stripe: &Stripe,
    offset_lo: usize,
    offset_hi: usize,
    materialize: bool,
) -> Vec<FoldedPair> {
    let mut pairs = Vec::new();
    let mut cursor = 0usize;
    for i in stripe.row_lo..stripe.row_hi {
        let row = &stripe.counts[cursor..cursor + i];
        let row_end = cursor + i;
        if row_end > offset_lo && cursor < offset_hi {
            let j_lo = offset_lo.saturating_sub(cursor);
            let j_hi = offset_hi.min(row_end) - cursor;
            for (j_off, slot) in row[j_lo..j_hi].iter().enumerate() {
                let j = j_lo + j_off;
                let counts = classified.counts_for_pair(slot, i, j);
                let kinship = counts.kinship();
                if kinship.is_nan() && floor.is_finite() {
                    continue;
                }
                if !passes_table_filter(kinship, Some(floor)) {
                    continue;
                }
                pairs.push(FoldedPair {
                    i,
                    j,
                    kinship,
                    row: materialize.then_some(KingTableRow { i, j, counts }),
                });
            }
        }
        cursor = row_end;
    }
    debug_assert_eq!(cursor, stripe.counts.len());
    pairs
}

fn folded_rows(pairs: Vec<FoldedPair>) -> Vec<KingTableRow> {
    pairs.into_iter().filter_map(|p| p.row).collect()
}

/// Public surface for `examples/king_related_scan_bench.rs`.
#[cfg(feature = "king-bench")]
pub mod bench {
    use super::{
        scan_stripes as scan_stripes_inner, StripeEmit as EmitInner,
        STRIPE_RECORD_BYTES as RECORD_BYTES,
    };
    use empiroar_core::genetic_utils::ETXRoaringGenotype;

    pub const STRIPE_RECORD_BYTES: usize = RECORD_BYTES;

    pub struct StripeEngineOutput {
        pub retained: usize,
        pub stripes: usize,
        pub resident_bytes: usize,
    }

    pub enum StripeEmit {
        Collect,
    }

    pub fn scan_stripes(
        variants: &[ETXRoaringGenotype],
        n: usize,
        floor: f64,
        memory_budget_bytes: usize,
        emit: StripeEmit,
    ) -> Result<StripeEngineOutput, crate::king::entities::KingError> {
        let StripeEmit::Collect = emit;
        let out = scan_stripes_inner(
            variants,
            n,
            floor,
            memory_budget_bytes,
            EmitInner::Collect {
                policy: super::EmitPolicy::collect_only(),
            },
        )?;
        Ok(StripeEngineOutput {
            retained: out.retained,
            stripes: out.stripes,
            resident_bytes: out.resident_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::king::kernel::{accumulate_codes, decode_codes, pair_index, pair_len};
    use crate::king::sparse_scan::apply_sparse_stripe;
    use empiroar_core::king_counts::KingCounts;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn geno(id: &str, codes: &[i8]) -> ETXRoaringGenotype {
        let mut g = ETXRoaringGenotype::new(id.to_string());
        for (i, &c) in codes.iter().enumerate() {
            let i = i as u32;
            match c {
                1 => g.hets.add(i),
                2 => g.encoded_homs.add(i),
                3 | -1 => g.missings.add(i),
                _ => {}
            }
        }
        g
    }

    fn dense_kept(variants: &[ETXRoaringGenotype], n: usize, floor: f64) -> Vec<KingTableRow> {
        let mut codes = vec![0u8; n];
        let mut acc = vec![KingCounts::default(); pair_len(n)];
        for g in variants {
            decode_codes(g, n, &mut codes);
            accumulate_codes(&codes, n, &mut acc);
        }
        let mut rows = Vec::new();
        for i in 1..n {
            for j in 0..i {
                let c = acc[pair_index(i, j)];
                let kinship = c.kinship();
                if kinship.is_nan() && floor.is_finite() {
                    continue;
                }
                if passes_table_filter(kinship, Some(floor)) {
                    rows.push(KingTableRow { i, j, counts: c });
                }
            }
        }
        rows
    }

    fn assert_match(got: &[KingTableRow], expect: &[KingTableRow]) {
        assert_eq!(got.len(), expect.len());
        for (g, e) in got.iter().zip(expect.iter()) {
            assert_eq!((g.i, g.j), (e.i, e.j));
            assert_eq!(g.counts, e.counts, "pair ({}, {})", g.i, g.j);
        }
    }

    fn scan(
        variants: &[ETXRoaringGenotype],
        n: usize,
        floor: f64,
        budget: usize,
    ) -> StripeEngineOutput {
        scan_stripes(
            variants,
            n,
            floor,
            budget,
            StripeEmit::Collect {
                policy: EmitPolicy::collect_only(),
            },
        )
        .unwrap()
    }

    fn mixed_cohort(n: usize, extra: usize, seed: u64) -> Vec<ETXRoaringGenotype> {
        let mut variants = Vec::new();
        variants.push(geno("hom", &vec![0; n]));
        let mut one = vec![0i8; n];
        one[3.min(n - 1)] = 1;
        variants.push(geno("rare_het", &one));
        let mut two = vec![0i8; n];
        two[1] = 2;
        two[(n / 5).max(1)] = 2;
        variants.push(geno("two_alt", &two));
        let mut dense = vec![0i8; n];
        for s in 0..8.min(n) {
            dense[s] = 1;
        }
        if n > 20 {
            dense[20] = 2;
        }
        variants.push(geno("dense", &dense));
        let mut rng = StdRng::seed_from_u64(seed);
        for v in 0..extra {
            let mut codes = vec![0i8; n];
            if rng.gen_bool(0.7) {
                let k = rng.gen_range(0..3);
                for _ in 0..k {
                    let s = rng.gen_range(0..n);
                    codes[s] = if rng.gen_bool(0.5) { 1 } else { 2 };
                }
            } else {
                for c in &mut codes {
                    *c = [0i8, 0, 0, 1, 2][rng.gen_range(0..5)];
                }
            }
            variants.push(geno(&format!("v{v}"), &codes));
        }
        variants
    }

    fn rare_heavy(n: usize, n_variants: usize) -> Vec<ETXRoaringGenotype> {
        let mut variants = Vec::with_capacity(n_variants);
        for v in 0..n_variants {
            let mut codes = vec![0i8; n];
            codes[v % n] = if v % 5 == 0 { 2 } else { 1 };
            variants.push(geno(&format!("rare{v}"), &codes));
        }
        variants
    }

    #[test]
    fn planner_eight_gib_at_444k_is_a_partial_stripe() {
        let n = 444_000usize;
        let budget = 8 * 1024 * 1024 * 1024usize;
        let row_hi = plan_stripe_end(n, 1, budget).unwrap();
        let bytes = stripe_pair_len(1, row_hi) * STRIPE_RECORD_BYTES;
        assert!(bytes <= budget, "stripe {bytes} exceeds {budget}");
        assert!(row_hi < n, "8 GiB must not cover the whole triangle");
        assert!(row_hi > 1);
        let next = plan_stripe_end(n, row_hi, budget).unwrap();
        let next_bytes = stripe_pair_len(row_hi, next) * STRIPE_RECORD_BYTES;
        assert!(next_bytes <= budget);
    }

    #[test]
    fn planner_refuses_when_one_row_exceeds_budget() {
        let n = 444_000usize;
        let one = min_stripe_row_bytes(n);
        let err = plan_stripe_end(n, n - 1, one - 1).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("--king-memory-mib"), "{msg}");
        assert!(msg.contains("444000"), "{msg}");
        let resident = one;
        assert!(resident_exceeds_budget(resident, n, resident + one - 1));
        assert!(!resident_exceeds_budget(0, n, one));
    }

    #[test]
    fn planner_one_stripe_when_budget_covers_the_triangle() {
        let n = 444_000usize;
        let budget = pair_len(n) * STRIPE_RECORD_BYTES;
        let row_hi = plan_stripe_end(n, 1, budget).unwrap();
        assert_eq!(row_hi, n);
        assert_eq!((1, row_hi), (1, n));
    }

    #[test]
    fn empty_variants_are_an_error_and_small_n_is_empty() {
        let err = scan_stripes(
            &[],
            8,
            0.0442,
            1 << 20,
            StripeEmit::Collect {
                policy: EmitPolicy::collect_only(),
            },
        )
        .unwrap_err();
        assert!(matches!(err, KingError::NoVariantsAfterFilter));
        let out = scan_stripes(
            &[geno("x", &[0, 1])],
            1,
            0.0442,
            1 << 20,
            StripeEmit::Collect {
                policy: EmitPolicy::collect_only(),
            },
        )
        .unwrap();
        assert!(out.rows.is_empty());
        assert_eq!(out.stripes, 0);
    }

    #[test]
    fn sparse_postings_and_margins_both_reduce_the_stripe_budget() {
        let n = 96;
        let mut codes = vec![0; n];
        codes[0..2].fill(1);
        let budget = one_row_bytes(n - 1) + n * STRIPE_RECORD_BYTES;
        let err = scan_stripes(
            &[geno("two_hets", &codes)],
            n,
            0.0442,
            budget,
            StripeEmit::Collect {
                policy: EmitPolicy::collect_only(),
            },
        )
        .unwrap_err();
        assert!(matches!(err, KingError::MemoryBudgetTooSmall {
            dense_variants: 0, need_bytes, ..
        } if need_bytes > budget));
    }

    #[test]
    fn mixed_cohort_matches_dense_at_three_budgets() {
        let n = 66usize;
        let variants = mixed_cohort(n, 70, 0x4B49_4E47);
        let floor = 0.0442;
        let expect = dense_kept(&variants, n, floor);
        let mut classified = ClassifiedGenotypes::new(n);
        classified.ingest(&variants).unwrap();
        let resident = resident_genotype_bytes(&classified);
        let full = resident + pair_len(n) * STRIPE_RECORD_BYTES;
        // Last row must fit. A budget of a few last-rows does not cover the
        // triangle, so the scan takes more than one stripe.
        let few_stripe = one_row_bytes(n - 1) * 3;
        assert!(few_stripe < pair_len(n) * STRIPE_RECORD_BYTES);
        assert!(plan_stripe_end(n, 1, few_stripe).unwrap() < n);
        let few = resident + few_stripe;
        let one = resident + one_row_bytes(n - 1);
        for (label, budget) in [("full", full), ("few", few), ("one", one)] {
            let got = scan(&variants, n, floor, budget);
            if label != "full" {
                assert!(
                    got.stripes > 1,
                    "{label} budget must stripe, stripes={}",
                    got.stripes
                );
            } else {
                assert_eq!(got.stripes, 1, "{label}");
            }
            assert!(got.n_sparse > 0, "expected sparse variants");
            assert_match(&got.rows, &expect);
        }
    }

    #[test]
    fn rare_heavy_matches_dense() {
        let n = 24usize;
        let variants = rare_heavy(n, 40);
        let floor = -1.0e9;
        let expect = dense_kept(&variants, n, floor);
        let budget = one_row_bytes(n - 1) * 4;
        let got = scan(&variants, n, floor, budget);
        assert_match(&got.rows, &expect);
    }

    #[test]
    fn sparse_missingness_matches_dense() {
        let n = 66usize; // max_sparse = 2
        let mut variants = mixed_cohort(n, 40, 0x4D49_5353);
        let mut ref_bg = vec![0i8; n];
        ref_bg[2] = 3;
        ref_bg[5] = 3;
        variants.push(geno("two_miss_ref", &ref_bg));
        let mut alt_bg = vec![2i8; n];
        alt_bg[7] = 3;
        alt_bg[9] = 3;
        variants.push(geno("two_miss_alt", &alt_bg));
        let mut miss_het = vec![0i8; n];
        miss_het[2] = 3;
        miss_het[9] = 1;
        variants.push(geno("miss_het", &miss_het));
        let floor = -1.0e9;
        let expect = dense_kept(&variants, n, floor);
        let mut classified = ClassifiedGenotypes::new(n);
        classified.ingest(&variants).unwrap();
        let budget = resident_genotype_bytes(&classified) + one_row_bytes(n - 1) * 3;
        let got = scan(&variants, n, floor, budget);
        assert!(got.stripes > 1, "stripes={}", got.stripes);
        assert_match(&got.rows, &expect);
    }

    #[test]
    fn n_1024_one_row_budget_matches_dense() {
        let n = 1024usize;
        let variants = mixed_cohort(n, 76, 0x1024_0001);
        let floor = 0.0442;
        let mut classified = ClassifiedGenotypes::new(n);
        classified.ingest(&variants).unwrap();
        let budget = resident_genotype_bytes(&classified) + one_row_bytes(n - 1);
        let got = scan(&variants, n, floor, budget);
        assert!(got.stripes > 1, "stripes={}", got.stripes);
        let expect = dense_kept(&variants, n, floor);
        assert_match(&got.rows, &expect);
    }

    #[test]
    fn suffix_related_pair_is_retained_across_stripes() {
        let n = 6usize;
        let n_variants = 80usize;
        let mut variants = Vec::with_capacity(n_variants);
        for v in 0..n_variants {
            let mut codes = vec![0i8; n];
            if v >= 64 {
                codes[0] = 1;
                codes[3] = 1;
            }
            variants.push(geno(&format!("v{v}"), &codes));
        }
        let floor = 0.0442;
        let mut classified = ClassifiedGenotypes::new(n);
        classified.ingest(&variants).unwrap();
        let stripe_budget = (1 + 2 + 3) * STRIPE_RECORD_BYTES;
        assert!(plan_stripe_end(n, 1, stripe_budget).unwrap() < n);
        let budget = resident_genotype_bytes(&classified) + stripe_budget;
        let got = scan(&variants, n, floor, budget);
        assert!(got.stripes > 1, "stripes={}", got.stripes);
        let shared = got.rows.iter().find(|r| r.i == 3 && r.j == 0).unwrap();
        assert_eq!(shared.counts.hethet, (n_variants - 64) as u64);
        let expect = dense_kept(&variants, n, floor);
        assert_match(&got.rows, &expect);
    }

    #[test]
    fn sparse_stripe_boundaries_match_the_full_triangle() {
        let mut rng = StdRng::seed_from_u64(0x5354_5249);
        for trial in 0..20 {
            let n = rng.gen_range(40..81);
            let n_variants = rng.gen_range(8..24);
            let mut variants = Vec::with_capacity(n_variants);
            for v in 0..n_variants {
                let mut codes = vec![0i8; n];
                match v % 5 {
                    0 => {}
                    1 => {
                        let k = rng.gen_range(1..=2);
                        for _ in 0..k {
                            codes[rng.gen_range(0..n)] = 1;
                        }
                    }
                    2 => {
                        codes.fill(3);
                        let k = rng.gen_range(0..=2);
                        for i in 0..k {
                            codes[rng.gen_range(0..n)] = [0i8, 1, 2][i % 3];
                        }
                    }
                    3 => {
                        codes.fill(2);
                        let k = rng.gen_range(1..=2);
                        for _ in 0..k {
                            codes[rng.gen_range(0..n)] = if rng.gen_bool(0.5) { 0 } else { 1 };
                        }
                    }
                    _ => {
                        let k = rng.gen_range(3..=6);
                        for _ in 0..k {
                            codes[rng.gen_range(0..n)] = [1i8, 2, 3][rng.gen_range(0..3)];
                        }
                    }
                }
                variants.push(geno(&format!("t{trial}v{v}"), &codes));
            }
            let mut classified = ClassifiedGenotypes::new(n);
            classified.ingest(&variants).unwrap();
            let mut full = vec![KingCountsU32::default(); pair_len(n)];
            apply_sparse_stripe(&classified, 1, n, &mut full);

            let mut boundaries = vec![1usize];
            let mut cursor = 1usize;
            while cursor < n {
                let step = rng.gen_range(1..=(n - cursor).min(7));
                cursor += step;
                boundaries.push(cursor.min(n));
                cursor = *boundaries.last().unwrap();
            }
            if *boundaries.last().unwrap() != n {
                boundaries.push(n);
            }
            let mut split = vec![KingCountsU32::default(); pair_len(n)];
            for w in boundaries.windows(2) {
                let (lo, hi) = (w[0], w[1]);
                let mut stripe = vec![KingCountsU32::default(); stripe_pair_len(lo, hi)];
                apply_sparse_stripe(&classified, lo, hi, &mut stripe);
                let base = pair_len(lo);
                split[base..base + stripe.len()].copy_from_slice(&stripe);
            }
            assert_eq!(split, full, "trial {trial} n={n}");
        }
    }

    #[test]
    fn memory_budget_below_resident_plus_one_row_errors() {
        let n = 66usize;
        let variants = mixed_cohort(n, 8, 1);
        let mut classified = ClassifiedGenotypes::new(n);
        classified.ingest(&variants).unwrap();
        let need = resident_genotype_bytes(&classified) + min_stripe_row_bytes(n);
        let err = scan_stripes_classified(
            &classified,
            0.0442,
            need - 1,
            StripeEmit::Collect {
                policy: EmitPolicy::collect_only(),
            },
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("--king-memory-mib"), "{msg}");
        assert!(msg.contains("dense"), "{msg}");
        assert!(matches!(
            err,
            KingError::MemoryBudgetTooSmall {
                dense_variants,
                ..
            } if dense_variants == classified.n_dense()
        ));
    }

    #[test]
    fn edge_budget_refuses_before_the_vec_grows_past_it() {
        use empiroar_core::king_counts::KingCounts;

        // Two pairs with kinship 0.5 (hethet only) and one with kinship 0.
        // A cutoff of 0.2 keeps the first two, so a one-edge budget fails on
        // the second push and never reserves past it.
        let n = 3usize;
        let rows = [
            KingTableRow {
                i: 1,
                j: 0,
                counts: KingCounts {
                    hethet: 8,
                    ..KingCounts::default()
                },
            },
            KingTableRow {
                i: 2,
                j: 0,
                counts: KingCounts {
                    hethet: 8,
                    ..KingCounts::default()
                },
            },
            KingTableRow {
                i: 2,
                j: 1,
                counts: KingCounts {
                    homhom: 8,
                    ..KingCounts::default()
                },
            },
        ];
        assert!(
            rows[0].counts.kinship() > 0.2,
            "hethet-only kinship {}",
            rows[0].counts.kinship()
        );
        assert!(
            rows[2].counts.kinship() <= 0.2 || rows[2].counts.kinship().is_nan(),
            "homhom-only kinship {} must not be an edge",
            rows[2].counts.kinship()
        );
        let pairs: Vec<FoldedPair> = rows
            .iter()
            .map(|row| FoldedPair {
                i: row.i,
                j: row.j,
                kinship: row.counts.kinship(),
                row: None,
            })
            .collect();
        let mut budget = EdgeBudget {
            cutoff: Some(0.2),
            budget_bytes: EDGE_RECORD_BYTES,
            edges: Vec::new(),
        };
        let err = budget.push_pairs(n, &pairs).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("--king-memory-mib"), "{msg}");
        assert!(msg.contains("2 edge"), "{msg}");
        assert!(matches!(
            err,
            KingError::EdgeBudgetExceeded {
                edges: 2,
                need_bytes,
                budget_bytes,
                ..
            } if need_bytes == 2 * EDGE_RECORD_BYTES && budget_bytes == EDGE_RECORD_BYTES
        ));
        assert_eq!(budget.edges.len(), 1, "the failing edge is not stored");
    }

    #[test]
    fn cutoff_edges_do_not_collect_table_rows() {
        let n = 8usize;
        let variants = mixed_cohort(n, 12, 3);
        let budget = 64 * 1024 * 1024;
        let collected = scan(&variants, n, 0.0, budget);
        let streamed = scan_stripes(
            &variants,
            n,
            0.0,
            budget,
            StripeEmit::Collect {
                policy: EmitPolicy {
                    collect_rows: false,
                    edge_cutoff: Some(-0.5),
                    edge_budget_bytes: budget,
                    table_filter: Some(0.2),
                },
            },
        )
        .unwrap();
        assert!(
            streamed.rows.is_empty(),
            "cutoff must not retain table rows"
        );
        let expect: Vec<(u32, u32)> = collected
            .rows
            .iter()
            .filter(|r| r.counts.kinship() > -0.5)
            .map(|r| (r.i as u32, r.j as u32))
            .collect();
        assert_eq!(streamed.edges, expect);
        assert!(!expect.is_empty(), "fixture should yield at least one edge");
    }

    #[test]
    fn parts_apply_table_filter_and_still_emit_lower_edges() {
        let n = 8usize;
        let variants = mixed_cohort(n, 12, 3);
        let dir = tempfile::tempdir().expect("tempdir");
        let sample_ids: Vec<String> = (0..n).map(|i| format!("S{i}")).collect();
        let budget = 64 * 1024 * 1024;
        let collected = scan(&variants, n, 0.0, budget);
        let streamed = scan_stripes(
            &variants,
            n,
            0.0,
            budget,
            StripeEmit::Parts {
                dir: dir.path().to_str().unwrap(),
                sample_ids: &sample_ids,
                report_counts: false,
                restriction: PairRestriction::All,
                policy: EmitPolicy {
                    collect_rows: false,
                    edge_cutoff: Some(0.05),
                    edge_budget_bytes: budget,
                    table_filter: Some(0.2),
                },
            },
        )
        .unwrap();
        assert!(streamed.rows.is_empty());
        let expect_edges: Vec<(u32, u32)> = collected
            .rows
            .iter()
            .filter(|r| r.counts.kinship() > 0.05)
            .map(|r| (r.i as u32, r.j as u32))
            .collect();
        assert_eq!(streamed.edges, expect_edges);
        let table_rows = collected
            .rows
            .iter()
            .filter(|r| r.counts.kinship() >= 0.2)
            .count();
        assert_eq!(streamed.retained, table_rows);
        assert!(
            table_rows < collected.rows.len(),
            "fixture should have rows between the cutoff and the table filter"
        );
    }
}
