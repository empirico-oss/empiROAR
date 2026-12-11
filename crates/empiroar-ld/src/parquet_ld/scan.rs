//! Per-chromosome window, index, and within-set scans.
//!
//! Decodes one chromosome in waves (or one allowlisted pass for a set) and
//! emits gate-passing pairs. Window sizes, `SCAN_CHUNK`, and
//! `WRITE_BATCH_ROWS` are unchanged.

use std::collections::HashSet;
use std::io;
use std::sync::Arc;

use rayon::prelude::*;

use crate::ld_prune::{PackMode, R2BoundSkip};
use crate::ld_stream::{
    classify_pair, decode_block_range, decode_block_range_counted, PreparedVariant,
};
use crate::sharded_sink::LdPairWriter;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;

use super::config::{EmitGates, LDConfig, LdMetrics};
use super::progress::{auto_wave_blocks, chrom_bp_window_comparisons, ChromDensity, LdProgress};
use super::writer::{
    build_pair_metric_batch, build_pair_metric_batch_indexed, compute_pair_metrics,
    referenced_signs, write_output_chunks, ChromCounters, EmitOptions, PairRow,
};

/// Outer-loop stripe for the parallel pair scan: keeps each rayon work unit
/// large enough that scheduling overhead is negligible.
const SCAN_CHUNK: usize = 128;

/// Rows per Arrow batch appended to the sink.
const WRITE_BATCH_ROWS: usize = 65_536;

/// Decode + scan one chromosome in memory-bounded waves, appending emitted
/// pairs to the shared sink. Returns the chromosome's counters.
pub(super) fn process_chromosome_ld(
    chrom: &str,
    blocks: &[&BlockMetadata],
    total_samples: u32,
    config: &LDConfig,
    writer: &mut dyn LdPairWriter,
    progress: &LdProgress,
    budget_bytes: u64,
) -> io::Result<ChromCounters> {
    let n_blocks = blocks.len();
    if n_blocks == 0 {
        return Ok(ChromCounters::default());
    }

    let qc = &config.variant_qc;
    let dense_on = config.dense_fast_path.is_enabled();
    let pack_gated = config.pack_mode == PackMode::Gated;
    let window_bp = config.window_kb as u64 * 1000;
    let window_variants = config.ld_window;
    let metrics = config.metrics;
    let emit = EmitOptions {
        extended: config.extended_metrics,
        index_identity: false,
    };
    let gates = EmitGates::from_config(config);
    // The signed kernel is needed for extended-metrics output (r_signed /
    // dprime_signed) or for a signed D' filter gate.
    let need_signed = config.extended_metrics || gates.needs_signed();
    // The minor-referenced sign + per-variant original-ALT freqs are needed for
    // the extended `phase` / `aaf*` columns and for the `window_dprime_minor`
    // gate.
    let need_minor = config.extended_metrics || gates.window_dprime_minor.is_some();

    let wave_blocks = if config.wave_blocks == 0 {
        auto_wave_blocks(n_blocks, total_samples, dense_on, budget_bytes)
    } else {
        config.wave_blocks
    }
    .max(1);

    let mut counters = ChromCounters::default();
    let mut wave_lo = 0usize;
    // Chromosome-global ordinal of the first interior variant of the current
    // wave. Advances by each wave's interior count so `interior_base + buf_idx`
    // is a stable, contiguous per-chromosome variant identity for unique-variant
    // dedup across waves (the halo continues the sequence into the next wave's
    // interior, which reuses these ordinals).
    let mut interior_base: u32 = 0;
    while wave_lo < n_blocks {
        let wave_hi = (wave_lo + wave_blocks).min(n_blocks);

        // Decode the wave's interior blocks once, in parallel. The counted
        // variant reports each block's pre-QC decoded total so the
        // per-chromosome `input` baseline reflects how many variants QC
        // removed. Only interior blocks contribute to `input`; halo blocks are
        // counted when they become a later wave's interior.
        let interior_decoded = decode_block_range_counted(
            chrom,
            blocks,
            wave_lo,
            wave_hi,
            qc,
            total_samples,
            None,
            dense_on,
            pack_gated,
        );
        let mut buf: Vec<PreparedVariant> = Vec::new();
        let mut wave_input = 0usize;
        for (block_input, bv) in interior_decoded {
            wave_input += block_input;
            buf.extend(bv);
        }
        let interior_count = buf.len();

        // Extend the right halo until the last interior variant's forward
        // window is fully resident (or the chromosome ends). Decoding here is
        // sequential, but the halo is small relative to the wave interior.
        let mut next_block = wave_hi;
        while next_block < n_blocks
            && !forward_window_covered(&buf, interior_count, window_variants, window_bp)
        {
            let halo_block = decode_block_range(
                chrom,
                blocks,
                next_block,
                next_block + 1,
                qc,
                total_samples,
                None,
                dense_on,
                pack_gated,
            );
            buf.extend(halo_block.into_iter().next().unwrap_or_default());
            next_block += 1;
        }

        counters.input += wave_input;
        counters.qc_pass += interior_count;
        if interior_count > 0 && buf.len() >= 2 {
            // Any D' gate requires D' to be computed, so `metrics == R2`
            // already implies no D' gate is active, so the r² bound skip may
            // apply.
            let r2_bound_skip = config.effective_r2_bound_skip();
            let (rows, wave_counters) = scan_interior(
                &buf,
                interior_count,
                interior_base,
                total_samples,
                window_variants,
                window_bp,
                gates,
                metrics,
                config.genotype_coding,
                r2_bound_skip,
                need_signed,
                need_minor,
                progress,
            );
            counters.add(&wave_counters);
            counters.pairs_emitted += rows.len();

            let output_schema = Arc::clone(writer.schema());
            write_output_chunks(
                writer,
                &rows,
                WRITE_BATCH_ROWS,
                |chunk| build_pair_metric_batch(&output_schema, &buf, chunk, metrics, emit),
                empiroar_core::cancel::is_cancelled,
            )?;
        }
        // A wave with fewer than two resident variants (a lone trailing
        // variant) has no in-window pairs to credit; the bp-window-aware
        // denominator is an estimate, not an exact triangle, so no catch-up
        // credit is needed to keep the bar meaningful.

        // Advance the global ordinal base past this wave's interior so the
        // next wave's `interior_base + buf_idx` continues the same sequence.
        interior_base = interior_base.saturating_add(interior_count as u32);
        // `buf` (the wave's resident genotypes) drops here -> bounded memory.
        wave_lo = wave_hi;
    }

    Ok(counters)
}

/// Index-variant analog of [`process_chromosome_ld`]. Only pairs that involve
/// at least one requested index variant reach the LD kernel; every
/// neighbor-vs-neighbor comparison is skipped.
///
/// The scan reuses the same left-to-right wave/right-halo decode as the
/// all-by-all reporter. Because each unordered in-window pair `(i, j)` with
/// `i < j` is still visited exactly once from its left endpoint, no left halo
/// is required: a backward neighbor of an index variant is emitted when the
/// scan reaches that (earlier) neighbor, whose forward window already contains
/// the index variant. When [`IndexTargets::region`] is set, the symmetric
/// `window_kb` / `window_variants` neighborhood is replaced by the explicit
/// base-pair region (both endpoints must fall inside it).
///
/// Returns the chromosome counters plus the set of requested index IDs that
/// were resident and QC-passing on this chromosome.
pub(super) fn process_chromosome_ld_index(
    chrom: &str,
    blocks: &[&BlockMetadata],
    total_samples: u32,
    config: &LDConfig,
    writer: &mut dyn LdPairWriter,
    index_ids: &HashSet<String>,
    progress: &LdProgress,
    budget_bytes: u64,
) -> io::Result<(ChromCounters, HashSet<String>)> {
    let n_blocks = blocks.len();
    let mut matched: HashSet<String> = HashSet::new();
    if n_blocks == 0 {
        return Ok((ChromCounters::default(), matched));
    }

    let qc = &config.variant_qc;
    let dense_on = config.dense_fast_path.is_enabled();
    let pack_gated = config.pack_mode == PackMode::Gated;
    let metrics = config.metrics;
    let emit = EmitOptions {
        extended: config.extended_metrics,
        // Index identity columns only ride on the extended report.
        index_identity: config.extended_metrics,
    };
    let gates = EmitGates::from_config(config);
    let need_signed = config.extended_metrics || gates.needs_signed();
    let need_minor = config.extended_metrics || gates.window_dprime_minor.is_some();

    // This chromosome's share of the progress denominator (the same
    // bp-window-aware estimate that computes `total_work`). Index mode scans
    // only pairs touching an index variant, so it cannot credit real
    // comparisons per scan-chunk the way the all-by-all path does; instead each
    // wave credits its proportional slice (interior variants / chromosome
    // variants) so the bar advances smoothly and still reaches the total.
    let chrom_variants: u64 = blocks.iter().map(|b| b.total_variants as u64).sum();
    let chrom_density = ChromDensity::from_blocks(blocks);
    let chrom_total_work = chrom_bp_window_comparisons(
        &chrom_density,
        config.window_kb as u64 * 1000,
        config.ld_window as u64,
    );

    // Region override replaces the symmetric window with an explicit bp span.
    // For halo coverage the effective forward reach is the region width (no
    // count cap); otherwise the configured window bounds apply.
    let region: Option<(u64, u64)> = config
        .index_targets
        .as_ref()
        .and_then(|t| t.region)
        .map(|(lo, hi)| (lo as u64, hi as u64));
    let (window_variants, window_bp) = match region {
        Some((lo, hi)) => (usize::MAX, hi.saturating_sub(lo)),
        None => (config.ld_window, config.window_kb as u64 * 1000),
    };

    let wave_blocks = if config.wave_blocks == 0 {
        auto_wave_blocks(n_blocks, total_samples, dense_on, budget_bytes)
    } else {
        config.wave_blocks
    }
    .max(1);

    let mut counters = ChromCounters::default();
    let mut wave_lo = 0usize;
    // See `process_chromosome_ld`: chromosome-global ordinal of this wave's
    // first interior variant, advanced by each wave's interior count.
    let mut interior_base: u32 = 0;
    while wave_lo < n_blocks {
        let wave_hi = (wave_lo + wave_blocks).min(n_blocks);

        let interior_decoded = decode_block_range_counted(
            chrom,
            blocks,
            wave_lo,
            wave_hi,
            qc,
            total_samples,
            None,
            dense_on,
            pack_gated,
        );
        let mut buf: Vec<PreparedVariant> = Vec::new();
        let mut wave_input = 0usize;
        for (block_input, bv) in interior_decoded {
            wave_input += block_input;
            buf.extend(bv);
        }
        let interior_count = buf.len();

        let mut next_block = wave_hi;
        while next_block < n_blocks
            && !forward_window_covered(&buf, interior_count, window_variants, window_bp)
        {
            let halo_block = decode_block_range(
                chrom,
                blocks,
                next_block,
                next_block + 1,
                qc,
                total_samples,
                None,
                dense_on,
                pack_gated,
            );
            buf.extend(halo_block.into_iter().next().unwrap_or_default());
            next_block += 1;
        }

        counters.input += wave_input;
        counters.qc_pass += interior_count;
        // Credit this wave's proportional slice of the chromosome's estimated
        // comparison count. Index mode cannot credit real comparisons per
        // scan-chunk (it scans only pairs touching an index variant), so this
        // uses the precomputed `chrom_total_work` (built from the same
        // bp-window-aware estimate as the global denominator) scaled by this
        // wave's interior share (interior variants / chromosome variants), which
        // keeps the bar advancing smoothly and reaching the total.
        if chrom_variants > 0 {
            progress.add(chrom_total_work * interior_count as u64 / chrom_variants);
        }

        // Flag every resident variant that is a requested index, and record
        // the interior ones as matched (each QC-pass variant is interior in
        // exactly one wave, so this unions to all resident index variants).
        let index_flags: Vec<bool> = buf
            .iter()
            .map(|v| index_ids.contains(&v.genotype.variant_id))
            .collect();
        for (k, flagged) in index_flags.iter().enumerate().take(interior_count) {
            if *flagged {
                matched.insert(buf[k].genotype.variant_id.clone());
            }
        }

        // Scan whenever any resident variant (interior OR right halo) is an
        // index: a halo index is still a valid right endpoint `j` for an
        // interior left endpoint `i`, so skipping here would drop the backward
        // neighbors of an index that straddles the wave boundary.
        let any_index_resident = index_flags.iter().any(|&f| f);
        if any_index_resident && interior_count > 0 && buf.len() >= 2 {
            let r2_bound_skip = config.effective_r2_bound_skip();
            let (rows, wave_counters) = scan_from_index(
                &buf,
                interior_count,
                interior_base,
                &index_flags,
                total_samples,
                window_variants,
                window_bp,
                region,
                gates,
                metrics,
                config.genotype_coding,
                r2_bound_skip,
                need_signed,
                need_minor,
            );
            counters.add(&wave_counters);
            counters.pairs_emitted += rows.len();

            let output_schema = Arc::clone(writer.schema());
            write_output_chunks(
                writer,
                &rows,
                WRITE_BATCH_ROWS,
                |chunk| {
                    build_pair_metric_batch_indexed(
                        &output_schema,
                        &buf,
                        chunk,
                        metrics,
                        emit,
                        Some(&index_flags),
                    )
                },
                empiroar_core::cancel::is_cancelled,
            )?;
        }

        interior_base = interior_base.saturating_add(interior_count as u32);
        wave_lo = wave_hi;
    }

    Ok((counters, matched))
}

/// Variant-set analog of [`process_chromosome_ld_index`]. Computes LD strictly
/// *within* an explicit variant set (or index-vs-set when index anchors are
/// present), bypassing the sliding window entirely so set members may be
/// arbitrarily far apart on the chromosome.
///
/// Unlike the window scan this decodes the whole chromosome once with a decode
/// allowlist restricted to the union of the index anchors and the set members,
/// so the resident buffer holds only the (small) requested variants. It then
/// runs a direct O(k²) pairwise kernel over that buffer. `k` is bounded by the
/// user-supplied list, so the quadratic scan is cheap and, crucially, correct
/// for distant pairs the window/halo scan would miss.
///
/// `requested_ids` is the union of index anchors and set members (used as the
/// decode allowlist and to flag resident anchors). Returns the chromosome
/// counters plus the set of requested IDs that were resident and QC-passing.
pub(super) fn process_chromosome_ld_within_set(
    chrom: &str,
    blocks: &[&BlockMetadata],
    total_samples: u32,
    config: &LDConfig,
    writer: &mut dyn LdPairWriter,
    requested_ids: &HashSet<String>,
    progress: &LdProgress,
) -> io::Result<(ChromCounters, HashSet<String>)> {
    let n_blocks = blocks.len();
    let mut matched: HashSet<String> = HashSet::new();
    if n_blocks == 0 {
        return Ok((ChromCounters::default(), matched));
    }

    let targets = config
        .index_targets
        .as_ref()
        .expect("within-set pairing requires index_targets");
    let index_ids: HashSet<&str> = targets.variant_ids.iter().map(String::as_str).collect();
    let set_ids: HashSet<&str> = targets.set_ids.iter().map(String::as_str).collect();
    // Index-vs-set restricts one endpoint to the anchors and the other to the
    // set; all-by-all-among-set (no anchors) pairs any two set members.
    let has_index = !index_ids.is_empty();

    let qc = &config.variant_qc;
    let dense_on = config.dense_fast_path.is_enabled();
    let pack_gated = config.pack_mode == PackMode::Gated;
    let metrics = config.metrics;
    let emit = EmitOptions {
        extended: config.extended_metrics,
        // index_variant / neighbor_variant only make sense when there is a
        // distinct anchor endpoint (index-vs-set). All-by-all among a set has
        // no anchor, so those columns are omitted even under extended metrics.
        index_identity: config.extended_metrics && has_index,
    };
    let gates = EmitGates::from_config(config);
    let need_signed = config.extended_metrics || gates.needs_signed();
    let need_minor = config.extended_metrics || gates.window_dprime_minor.is_some();

    // Decode every block on this chromosome, keeping only the requested
    // variants (union of anchors + set members). The resident buffer is small
    // by construction, so a single non-waved gather is safe. The counted
    // decode reports allowlisted pre-QC variants as `input` (a non-allowlisted
    // variant never enters the analysis).
    let decoded = decode_block_range_counted(
        chrom,
        blocks,
        0,
        n_blocks,
        qc,
        total_samples,
        Some(requested_ids),
        dense_on,
        pack_gated,
    );
    let mut buf: Vec<PreparedVariant> = Vec::new();
    let mut input = 0usize;
    for (block_input, bv) in decoded {
        input += block_input;
        buf.extend(bv);
    }

    let mut counters = ChromCounters::default();
    counters.input += input;
    counters.qc_pass += buf.len();

    // Which resident variants are index anchors vs set members. In index-vs-set
    // mode `index_flags` marks anchors and pairs must be anchor-vs-set; in
    // all-by-all-among-set mode every resident variant is a set member and
    // `index_flags` is unused by the emit predicate.
    let mut index_flags: Vec<bool> = Vec::with_capacity(buf.len());
    for v in &buf {
        let id = v.genotype.variant_id.as_str();
        let is_index = index_ids.contains(id);
        let is_set = set_ids.contains(id);
        if is_index || is_set {
            matched.insert(v.genotype.variant_id.clone());
        }
        index_flags.push(is_index);
    }

    if buf.len() >= 2 {
        let r2_bound_skip = config.effective_r2_bound_skip();
        let (rows, scan_counters) = scan_within_set(
            &buf,
            &index_flags,
            has_index,
            total_samples,
            gates,
            metrics,
            config.genotype_coding,
            r2_bound_skip,
            need_signed,
            need_minor,
        )?;
        counters.add(&scan_counters);
        counters.pairs_emitted += rows.len();

        let output_schema = Arc::clone(writer.schema());
        write_output_chunks(
            writer,
            &rows,
            WRITE_BATCH_ROWS,
            |chunk| {
                build_pair_metric_batch_indexed(
                    &output_schema,
                    &buf,
                    chunk,
                    metrics,
                    emit,
                    Some(&index_flags),
                )
            },
            empiroar_core::cancel::is_cancelled,
        )?;
    }

    // Credit the whole chromosome's estimated work at once: the set scan is a
    // single bounded pass, not a wave sequence.
    let chrom_variants: u64 = blocks.iter().map(|b| b.total_variants as u64).sum();
    progress.add(chrom_variants);

    Ok((counters, matched))
}

/// True when the last interior variant's forward window is fully contained
/// in `buf` (so no later block can add a qualifying neighbor). A neighbor
/// qualifies only when within BOTH the count and kb bounds, so the window is
/// covered once the buffer reaches the count bound OR exceeds the kb bound.
#[inline]
fn forward_window_covered(
    buf: &[PreparedVariant],
    interior_count: usize,
    window_variants: usize,
    window_bp: u64,
) -> bool {
    if interior_count == 0 {
        return true;
    }
    let last = interior_count - 1;
    let n = buf.len();
    // Count bound covered: there are >= window_variants variants after `last`.
    if n > last.saturating_add(window_variants) {
        return true;
    }
    // kb bound covered: the buffer's last variant is beyond `last`'s window.
    buf[n - 1].position > buf[last].position.saturating_add(window_bp)
}

/// Parallel forward pair scan over the interior variants `[0, interior_count)`
/// of a wave's resident buffer. Each interior variant `i` is compared to its
/// forward neighbors `j` within both the count and kb windows; metrics are
/// computed via the shared kernels and pairs passing the thresholds are
/// emitted. Returns the emitted rows plus routing counters.
#[allow(clippy::too_many_arguments)]
pub(super) fn scan_interior(
    buf: &[PreparedVariant],
    interior_count: usize,
    interior_base: u32,
    total_samples: u32,
    window_variants: usize,
    window_bp: u64,
    gates: EmitGates,
    metrics: LdMetrics,
    coding: DatasetGenotypeCoding,
    r2_bound_skip: R2BoundSkip,
    need_signed: bool,
    need_minor: bool,
    progress: &LdProgress,
) -> (Vec<PairRow>, ChromCounters) {
    let r2_skip_threshold = gates.r2_skip_threshold();
    let n_buf = buf.len();
    let chunk_starts: Vec<usize> = (0..interior_count).step_by(SCAN_CHUNK).collect();

    let chunk_out: Vec<(Vec<PairRow>, ChromCounters)> = chunk_starts
        .into_par_iter()
        .map(|chunk_start| {
            let chunk_end = (chunk_start + SCAN_CHUNK).min(interior_count);
            let mut local: Vec<PairRow> = Vec::new();
            let mut c = ChromCounters::default();
            // Actual in-window pairs this chunk visits, i.e. the neighbors that
            // survive the base-pair window `break`. This is the real kernel work
            // and is credited to progress on the same "estimated kernel
            // comparison" scale as the bp-window-aware denominator, so percent
            // tracks true progress instead of the count-window span (which, in
            // kb-mode, over-counts the denominator by one to two orders of
            // magnitude and stalled the bar).
            let mut chunk_visited: u64 = 0;

            for i in chunk_start..chunk_end {
                let vi = &buf[i];
                // Count window: j - i <= window_variants (buffer indices are
                // contiguous QC-passing variants in position order).
                let max_j = i
                    .saturating_add(window_variants)
                    .saturating_add(1)
                    .min(n_buf);
                for (vj_idx, vj) in buf.iter().enumerate().take(max_j).skip(i + 1) {
                    if vj.position > vi.position && vj.position - vi.position > window_bp {
                        break;
                    }
                    // Reached here => `vj` is inside the base-pair window: count
                    // it as a visited kernel comparison regardless of the r²
                    // bound skip (the skip still inspected the pair).
                    chunk_visited += 1;

                    if r2_bound_skip.skips_pair_counted(
                        vi,
                        vj,
                        total_samples,
                        r2_skip_threshold,
                        &mut c.pair_counters,
                    ) {
                        c.r2_bound_skipped += 1;
                        continue;
                    }

                    c.pair_counters.record(classify_pair(vi, vj));

                    let (r2, d_prime, stored_sign) =
                        compute_pair_metrics(vi, vj, total_samples, metrics, need_signed);
                    let (alt_sign, minor_sign, aaf1, aaf2) =
                        referenced_signs(stored_sign, vi, vj, total_samples, coding, need_minor);
                    if !gates.emit(r2, d_prime, alt_sign, minor_sign) {
                        continue;
                    }

                    // Both endpoints appear in an emitted pair. Record their
                    // chromosome-global ordinals for the distinct-variant count;
                    // `interior_base + buf_idx` dedups across waves.
                    c.unique_variants.insert(interior_base + i as u32);
                    c.unique_variants.insert(interior_base + vj_idx as u32);

                    local.push(PairRow {
                        left_idx: i as u32,
                        right_idx: vj_idx as u32,
                        r2,
                        d_prime,
                        sign: alt_sign,
                        minor_sign,
                        aaf1,
                        aaf2,
                    });
                }
            }

            // Credit the in-window pairs this chunk actually visited, matching
            // the bp-window-aware denominator's unit. Crediting here (in the
            // parallel scan) rather than once per wave gives smooth sub-wave
            // progress, so even a single large chromosome that fits in one wave
            // reports incremental percent.
            progress.add(chunk_visited);

            (local, c)
        })
        .collect();

    let total_len: usize = chunk_out.iter().map(|(rows, _)| rows.len()).sum();
    let mut rows = Vec::with_capacity(total_len);
    let mut counters = ChromCounters::default();
    for (chunk_rows, chunk_counters) in chunk_out {
        counters.add(&chunk_counters);
        rows.extend(chunk_rows);
    }
    (rows, counters)
}

/// Index-restricted forward pair scan. Like [`scan_interior`], each interior
/// variant `i` is compared to its forward neighbors `j`, but the LD kernel
/// only runs for pairs where at least one endpoint is a requested index
/// variant (`index_flags`). Because every unordered pair is still visited once
/// from its left endpoint, both the forward and backward neighbors of an index
/// variant are captured (the backward ones when the scan reaches the earlier
/// neighbor and finds the index as its right endpoint), so each qualifying
/// pair is emitted exactly once.
///
/// When `region` is `Some((lo, hi))`, the symmetric window is replaced by the
/// inclusive base-pair region: both endpoints must lie inside `[lo, hi]` and
/// the count window is unbounded.
#[allow(clippy::too_many_arguments)]
pub(super) fn scan_from_index(
    buf: &[PreparedVariant],
    interior_count: usize,
    interior_base: u32,
    index_flags: &[bool],
    total_samples: u32,
    window_variants: usize,
    window_bp: u64,
    region: Option<(u64, u64)>,
    gates: EmitGates,
    metrics: LdMetrics,
    coding: DatasetGenotypeCoding,
    r2_bound_skip: R2BoundSkip,
    need_signed: bool,
    need_minor: bool,
) -> (Vec<PairRow>, ChromCounters) {
    let n_buf = buf.len();
    let r2_skip_threshold = gates.r2_skip_threshold();
    let chunk_starts: Vec<usize> = (0..interior_count).step_by(SCAN_CHUNK).collect();

    let chunk_out: Vec<(Vec<PairRow>, ChromCounters)> = chunk_starts
        .into_par_iter()
        .map(|chunk_start| {
            let chunk_end = (chunk_start + SCAN_CHUNK).min(interior_count);
            let mut local: Vec<PairRow> = Vec::new();
            let mut c = ChromCounters::default();

            for i in chunk_start..chunk_end {
                let vi = &buf[i];
                let idx_i = index_flags[i];
                // In region mode the left endpoint must be inside the region.
                if let Some((lo, hi)) = region {
                    if vi.position < lo || vi.position > hi {
                        continue;
                    }
                }
                let max_j = i
                    .saturating_add(window_variants)
                    .saturating_add(1)
                    .min(n_buf);
                for (vj_idx, vj) in buf.iter().enumerate().take(max_j).skip(i + 1) {
                    match region {
                        // Region mode: buffer is position-sorted, so once we
                        // pass the region's upper bound no further neighbor
                        // qualifies.
                        Some((_, hi)) => {
                            if vj.position > hi {
                                break;
                            }
                        }
                        None => {
                            if vj.position > vi.position && vj.position - vi.position > window_bp {
                                break;
                            }
                        }
                    }

                    // Only pairs that touch an index variant reach the kernel.
                    if !(idx_i || index_flags[vj_idx]) {
                        continue;
                    }

                    if r2_bound_skip.skips_pair_counted(
                        vi,
                        vj,
                        total_samples,
                        r2_skip_threshold,
                        &mut c.pair_counters,
                    ) {
                        c.r2_bound_skipped += 1;
                        continue;
                    }

                    c.pair_counters.record(classify_pair(vi, vj));

                    let (r2, d_prime, stored_sign) =
                        compute_pair_metrics(vi, vj, total_samples, metrics, need_signed);
                    let (alt_sign, minor_sign, aaf1, aaf2) =
                        referenced_signs(stored_sign, vi, vj, total_samples, coding, need_minor);
                    if !gates.emit(r2, d_prime, alt_sign, minor_sign) {
                        continue;
                    }

                    // Both endpoints appear in an emitted pair. Record their
                    // chromosome-global ordinals for the distinct-variant count;
                    // `interior_base + buf_idx` dedups across waves.
                    c.unique_variants.insert(interior_base + i as u32);
                    c.unique_variants.insert(interior_base + vj_idx as u32);

                    local.push(PairRow {
                        left_idx: i as u32,
                        right_idx: vj_idx as u32,
                        r2,
                        d_prime,
                        sign: alt_sign,
                        minor_sign,
                        aaf1,
                        aaf2,
                    });
                }
            }

            (local, c)
        })
        .collect();

    let total_len: usize = chunk_out.iter().map(|(rows, _)| rows.len()).sum();
    let mut rows = Vec::with_capacity(total_len);
    let mut counters = ChromCounters::default();
    for (chunk_rows, chunk_counters) in chunk_out {
        counters.add(&chunk_counters);
        rows.extend(chunk_rows);
    }
    (rows, counters)
}

/// Direct O(k²) pairwise kernel over a resident buffer of variant-set members
/// (see [`process_chromosome_ld_within_set`]). Unlike [`scan_from_index`] this
/// applies no window or region bound: every unordered pair `(i, j)`, `i < j`,
/// in `buf` is a candidate, so distant set members are compared. The same
/// `gates.emit` decides emission, so a set can be filtered to an r²/D'
/// threshold exactly like the window paths.
///
/// When `has_index` is `true` the run is index-vs-set: a pair is a candidate
/// only when exactly one endpoint is an index anchor (`index_flags[i] ^
/// index_flags[j]`), i.e. anchor-vs-set. Anchor-vs-anchor and set-vs-set pairs
/// are skipped. When `has_index` is `false` (all-by-all among the set) every
/// resident pair is a candidate.
#[allow(clippy::too_many_arguments)]
pub(super) fn scan_within_set(
    buf: &[PreparedVariant],
    index_flags: &[bool],
    has_index: bool,
    total_samples: u32,
    gates: EmitGates,
    metrics: LdMetrics,
    coding: DatasetGenotypeCoding,
    r2_bound_skip: R2BoundSkip,
    need_signed: bool,
    need_minor: bool,
) -> io::Result<(Vec<PairRow>, ChromCounters)> {
    let n_buf = buf.len();
    let r2_skip_threshold = gates.r2_skip_threshold();
    let chunk_starts: Vec<usize> = (0..n_buf).step_by(SCAN_CHUNK).collect();

    let chunk_out: Vec<(Vec<PairRow>, ChromCounters)> = chunk_starts
        .into_par_iter()
        .map(|chunk_start| {
            empiroar_core::cancel::check_cancelled_io()?;
            let chunk_end = (chunk_start + SCAN_CHUNK).min(n_buf);
            let mut local: Vec<PairRow> = Vec::new();
            let mut c = ChromCounters::default();

            for i in chunk_start..chunk_end {
                let vi = &buf[i];
                for (vj_idx, vj) in buf.iter().enumerate().take(n_buf).skip(i + 1) {
                    if vj_idx % 1024 == 0 {
                        empiroar_core::cancel::check_cancelled_io()?;
                    }
                    // Index-vs-set: exactly one endpoint must be an anchor.
                    // All-by-all-among-set: every pair qualifies.
                    if has_index && (index_flags[i] == index_flags[vj_idx]) {
                        continue;
                    }

                    if r2_bound_skip.skips_pair_counted(
                        vi,
                        vj,
                        total_samples,
                        r2_skip_threshold,
                        &mut c.pair_counters,
                    ) {
                        c.r2_bound_skipped += 1;
                        continue;
                    }

                    c.pair_counters.record(classify_pair(vi, vj));

                    let (r2, d_prime, stored_sign) =
                        compute_pair_metrics(vi, vj, total_samples, metrics, need_signed);
                    let (alt_sign, minor_sign, aaf1, aaf2) =
                        referenced_signs(stored_sign, vi, vj, total_samples, coding, need_minor);
                    if !gates.emit(r2, d_prime, alt_sign, minor_sign) {
                        continue;
                    }

                    // Single-pass set scan: buffer indices are the ordinals.
                    c.unique_variants.insert(i as u32);
                    c.unique_variants.insert(vj_idx as u32);

                    local.push(PairRow {
                        left_idx: i as u32,
                        right_idx: vj_idx as u32,
                        r2,
                        d_prime,
                        sign: alt_sign,
                        minor_sign,
                        aaf1,
                        aaf2,
                    });
                }
            }

            Ok((local, c))
        })
        .collect::<io::Result<Vec<_>>>()?;

    let total_len: usize = chunk_out.iter().map(|(rows, _)| rows.len()).sum();
    let mut rows = Vec::with_capacity(total_len);
    let mut counters = ChromCounters::default();
    for (chunk_rows, chunk_counters) in chunk_out {
        counters.add(&chunk_counters);
        rows.extend(chunk_rows);
    }
    Ok((rows, counters))
}
