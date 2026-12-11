//! Window-based pairwise LD reporter (`plink --r2` analog).
//!
//! Computes and materializes pairwise LD (`r²`, optionally `D'`) for every
//! variant pair inside a genomic window, writing the surviving pairs to a
//! parquet dataset. Unlike LD pruning (which only needs an above/below
//! threshold *decision* per pair and so computes r² only), the reporter
//! materializes metrics for downstream use, so `D'` is meaningful but
//! optional.
//!
//! ## Convergence with the prune engine
//!
//! Both this reporter and [`crate::ld_prune`] consume the same shared
//! streaming / QC / pack pipeline (`crate::ld_stream`): decode Roar
//! blocks, sort within block, run per-sample-set variant QC, and (when the
//! dense fast path is on) build packed bit-planes + bitset-missing
//! structures so each pair routes to the cheapest bit-identical kernel.
//!
//! ## Memory model
//!
//! Chromosomes are processed **serially** (one at a time), each in
//! left-to-right **waves**: a wave decodes its interior blocks (plus a right
//! halo large enough to cover the forward window of its last interior variant)
//! once, in parallel, into a resident buffer, then scans the interior in
//! parallel. Because reporter pairs are independent (no pruning cascade), the
//! scan is embarrassingly parallel and needs no boundary verification. The
//! inner block-decode and pair-scan already saturate the thread pool from a
//! single chromosome, so the outer per-chromosome loop is intentionally serial
//! (see [`calculate_ld`]): cross-chromosome fan-out adds no throughput but
//! would multiply resident-wave memory by the number of chromosomes in flight.
//! With the serial loop, peak resident genotypes are bounded to a single wave
//! window (`wave_blocks`), so whole-genome runs stay memory-safe.
//!
//! On the auto path (`--wave-blocks 0`), the wave size is derived from a RAM
//! budget scaled to the sample count ([`auto_wave_blocks`]) rather than a fixed
//! block cap, so large-sample datasets shrink the wave instead of OOMing.
//! Chromosomes smaller than the resolved cap run as a single wave for maximum
//! within-chromosome parallelism. This memory model is specific to the window
//! reporter; `ld-prune` retains cross-chromosome parallelism.

use std::collections::HashSet;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::container_scope::union_decode_scope;
use empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;

mod config;
mod inter;
pub(crate) mod plan;
mod progress;
mod scan;
mod writer;

pub use config::{validate_index_region, IndexPairing, IndexTargets, LDConfig, LdMetrics};
pub(crate) use plan::{group_blocks_by_chromosome, planning_selection_plan};
pub use writer::{make_ld_schema, LdChromosomeStats, LdReportSummary};

use inter::calculate_ld_inter_chrom;
use plan::{claim_ld_chromosomes_before_read, ld_plan_chromosomes, LD_BLOCK_VARIANTS};
use progress::{
    chrom_bp_window_comparisons, detected_ram_bytes, ld_progress, per_variant_bytes, ChromDensity,
    WAVE_MEMORY_FRACTION,
};
use scan::{process_chromosome_ld, process_chromosome_ld_index, process_chromosome_ld_within_set};
use writer::{
    complete_chromosome, complete_output, make_ld_schema_with, open_ld_output, ChromCounters,
    EmitOptions,
};

/// Master indices of include-list ids that exist in the panel.
///
/// An id absent from the master has no bit. `total_samples` stays the list
/// length, so that id is still missing after remap. `None` is a full-cohort
/// plan: no scope, every container.
pub(crate) fn sample_decode_scope(
    repo: &dyn GenotypeRepository,
    sample_ids: Option<&[String]>,
) -> Option<croaring::Bitmap> {
    let ids = sample_ids?;
    let index = repo
        .as_any()
        .downcast_ref::<ParquetGenotypeRepository>()?
        .sample_index();
    let mut present = croaring::Bitmap::new();
    for id in ids {
        if let Some(master_index) = index.get_index(id) {
            present.add(master_index);
        }
    }
    Some(union_decode_scope(&[&present]))
}

pub(crate) fn log_decode_stats(started: &DecodeIoSnapshot) {
    let decode = DecodeIoSnapshot::capture().delta(started);
    log::debug!("{}", decode.summary_line());
}

pub(crate) struct DecodeStatsGuard<'a> {
    pub(crate) started: &'a DecodeIoSnapshot,
    pub(crate) armed: bool,
}

impl Drop for DecodeStatsGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            log_decode_stats(self.started);
        }
    }
}

/// Render the active variant QC thresholds for the run header. `none` when no
/// MAC/MAF/missingness filter is set; the monomorphic (zero-variance) drop is
/// always applied and noted so the `input`/`qc_pass` gap is fully explained.
pub(super) fn describe_variant_qc(qc: &SampleSetVariantQcConfig) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(v) = qc.min_mac {
        parts.push(format!("min_mac={v}"));
    }
    if let Some(v) = qc.max_mac {
        parts.push(format!("max_mac={v}"));
    }
    if let Some(v) = qc.min_maf {
        parts.push(format!("min_maf={v}"));
    }
    if let Some(v) = qc.max_maf {
        parts.push(format!("max_maf={v}"));
    }
    if let Some(v) = qc.max_missingness {
        parts.push(format!("max_missing={v}"));
    }
    if parts.is_empty() {
        "none (monomorphic variants still dropped)".to_string()
    } else {
        format!("{} (plus monomorphic drop)", parts.join(" "))
    }
}

/// Run the window-LD reporter using any [`GenotypeRepository`]. The caller
/// supplies the repository's total sample count; when `config.sample_ids`
/// selects a subset, that count is overridden by the subset size and the
/// decoded bitmaps are reindexed to it.
pub fn calculate_ld(
    repo: &dyn GenotypeRepository,
    repo_total_samples: u32,
    config: LDConfig,
    output_uri: &str,
    storage: Arc<dyn empiroar_storage::StorageBackend>,
) -> io::Result<LdReportSummary> {
    let entity_type = repo.genetic_entity_type();
    if !entity_type.is_positional() {
        return Err(io::Error::other(format!(
            "LD is defined only for positional entities; dataset entity type is {entity_type}."
        )));
    }
    config.validate_emit_gates()?;
    let decode_io_at_start = DecodeIoSnapshot::capture();
    let mut decode_guard = DecodeStatsGuard {
        started: &decode_io_at_start,
        armed: true,
    };

    if config.inter_chrom {
        let result =
            calculate_ld_inter_chrom(repo, repo_total_samples, &config, output_uri, storage);
        decode_guard.armed = false;
        log_decode_stats(&decode_io_at_start);
        return result;
    }

    let start = Instant::now();
    let r2_bound_skip = config.effective_r2_bound_skip();
    log::info!(
        "LD report: window_kb={} window_variants={} window_r2={:?} metrics={:?} r2_bound_skip={} dense_fast_path={:?} pack_mode={:?}",
        config.window_kb,
        config.ld_window,
        config.window_r2,
        config.metrics,
        r2_bound_skip,
        config.dense_fast_path,
        config.pack_mode,
    );
    // Surface the variant QC filter in force so the per-chromosome
    // `input`/`qc_pass`/`dropped_qc` numbers below are attributable to a stated
    // threshold set (PLINK prints the filters it applied; this mirrors that).
    log::info!(
        "LD report: variant QC filter {}",
        describe_variant_qc(&config.variant_qc)
    );

    // Index-variant mode: precompute the requested ID set once. When present,
    // only pairs touching a requested index variant are computed. For the
    // within-set pairing the "requested" IDs the reconciliation reports on are
    // the union of the index anchors and the explicit set members. Resolved here
    // rather than at the per-chromosome dispatch because the block plan below
    // needs to know whether those IDs bound the candidate universe.
    let index_ids: Option<HashSet<String>> = config.index_targets.as_ref().map(|t| {
        t.variant_ids
            .iter()
            .chain(t.set_ids.iter())
            .cloned()
            .collect()
    });
    let within_set = config
        .index_targets
        .as_ref()
        .is_some_and(|t| t.pairing == IndexPairing::WithinSet);

    // Push the chromosome allowlist into the block plan so `plan_blocks` skips
    // reading parquet footers for files on non-target chromosomes. Without this
    // the planner reads one footer per file across the *entire* dataset and only
    // discards non-target chromosomes afterward (below); on a remote (S3/GCS)
    // all-chromosome roar each skipped file avoids a serialized footer round
    // trip, so a single-chromosome report now plans in proportion to that
    // chromosome's files instead of the whole genome. This mirrors the pushdown
    // the GWAS streaming runner already performs. The plan is bound to a local
    // so it outlives `request`, which borrows it.
    //
    // `WithinSet` pairing hands the candidate ids over as well: there the
    // requested set genuinely *is* the candidate universe
    // (`process_chromosome_ld_within_set` decodes with `Some(requested_ids)` and
    // pairs only within it), so files and row groups holding no candidate can be
    // skipped outright and the id set can ride down as a `RowFilter`.
    //
    // `Touching` pairing must NOT get the ids, and this is the one way the
    // change silently shrinks a report. There a neighbour is "whatever falls
    // inside the window", which is why `process_chromosome_ld_index` decodes
    // with no allowlist on purpose; restricting the plan to the index ids would
    // prune the row groups those legitimate window partners live in.
    let candidate_ids = index_ids.as_ref().filter(|_| within_set);
    let id_pushdown = candidate_ids.is_some();
    let (target_chroms, skipped_partitions) =
        ld_plan_chromosomes(repo, &config, storage.as_ref(), output_uri)?;
    claim_ld_chromosomes_before_read(
        storage.as_ref(),
        output_uri,
        &config,
        target_chroms.as_ref(),
    )?;
    let planning_plan = planning_selection_plan(target_chroms.as_ref(), candidate_ids);
    let decode_scope = sample_decode_scope(repo, config.sample_ids.as_deref());
    // Alignment is what makes the id `RowFilter` apply at all (see
    // `BlockPlanRequest::row_group_aligned`), and it is only safe where a block
    // is a pure decode unit. That holds for the within-set scan — one bounded
    // pass over every block on the chromosome — but not for the window scan,
    // whose wave/halo logic reasons about block boundaries, so it is gated on
    // the same condition as the pushdown.
    let mut request = BlockPlanRequest::new(LD_BLOCK_VARIANTS)
        .row_group_aligned(id_pushdown)
        .with_selection_plan_opt(planning_plan.as_ref());
    if let Some(ids) = config.sample_ids.as_deref() {
        request = request.with_sample_filter(ids);
    }
    if let Some(scope) = decode_scope.as_ref() {
        request = request.with_decode_scope(scope);
    }
    let total_samples = match &config.sample_ids {
        Some(ids) => ids.len() as u32,
        None => repo_total_samples,
    };
    log::info!("LD report: {total_samples} samples in LD set");

    let blocks = repo
        .plan_blocks(&request)
        .map_err(|e| io::Error::other(format!("plan_blocks failed: {e}")))?;

    let mut by_chromosome = group_blocks_by_chromosome(&blocks);
    if !config.target_chromosomes.is_empty() {
        let filter: HashSet<&str> = config
            .target_chromosomes
            .iter()
            .map(String::as_str)
            .collect();
        by_chromosome.retain(|chrom, _| filter.contains(chrom.as_str()));
    }
    // Planner emits blocks in (chrom, min_pos) order; re-sort within each
    // chromosome to undo HashMap iteration shuffle before scanning.
    for chrom_blocks in by_chromosome.values_mut() {
        chrom_blocks.sort_by_key(|b| b.block_index);
    }
    log::info!(
        "LD report: planned {} blocks across {} chromosomes",
        blocks.len(),
        by_chromosome.len()
    );

    // Progress denominator: the estimated per-chromosome *kernel* comparison
    // count summed over the chromosomes actually scanned. Prior versions used
    // the exact count-window triangle here, but in kb-mode (a huge
    // `--window-variants` with a modest `--window-kb`) that collapses to the
    // full all-pairs ceiling `n*(n-1)/2`, one to two orders of magnitude above
    // the real work the bp window admits — the bar stalled at a small fraction
    // and jumped to done. The bp-window-aware estimate models forward neighbors
    // at the local (per row group) variant density inside `window_bp`, capped
    // by the count-window triangle, so it shares the actual-comparison unit the
    // scan now credits (percent tracks real work, ETA is meaningful). Shrinks
    // with a `--target-chromosomes` subset since it iterates retained chromosomes.
    let w = config.ld_window as u64;
    let window_bp = config.window_kb as u64 * 1000;
    let total_work: u64 = by_chromosome
        .values()
        .map(|chrom_blocks| {
            // Aggregate to physical row groups first so density is anchored on
            // each group's true count/span, not a block-plan segment slice that
            // inherits the whole group's span (which understated density ~3×).
            let density = ChromDensity::from_blocks(chrom_blocks);
            chrom_bp_window_comparisons(&density, window_bp, w)
        })
        .sum();
    let progress = Arc::new(ld_progress(
        total_work,
        config.report_progress,
        config.progress_interval_secs,
    ));
    if config.report_progress {
        // Define the unit up front so the percent/est_time_remaining lines are
        // self-explanatory: one work unit is one estimated kernel comparison
        // (a forward neighbor inside both the count and base-pair windows), and
        // the scan credits the pairs it actually visits against it.
        log::info!(
            "LD progress: tracking {} work units across {} blocks (1 work unit = 1 estimated kernel comparison within window_kb={} window_variants={})",
            total_work,
            blocks.len(),
            config.window_kb,
            config.ld_window,
        );
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(config.num_threads)
        .build()
        .unwrap_or_else(|_| rayon::ThreadPoolBuilder::new().build().unwrap());

    // Auto wave-size budget: the window outer loop is serial, so at most one
    // wave is resident and the whole RAM fraction funds it. Compute the budget
    // once and thread it into the per-chromosome scans, where the auto path
    // (`--wave-blocks 0`) turns it into a sample-count-aware block cap. An
    // explicit `--wave-blocks` bypasses this entirely.
    let dense_on = config.dense_fast_path.is_enabled();
    let ram_bytes = detected_ram_bytes();
    let budget_bytes = ((ram_bytes as f64) * WAVE_MEMORY_FRACTION) as u64;
    if config.wave_blocks == 0 {
        log::info!(
            "LD report: auto wave sizing (serial per-chromosome scan): detected_ram={:.1} GiB, fraction={}, per_variant~={} B (dense={}), wave budget={:.1} GiB",
            ram_bytes as f64 / 1_073_741_824.0,
            WAVE_MEMORY_FRACTION,
            per_variant_bytes(total_samples, dense_on),
            dense_on,
            budget_bytes as f64 / 1_073_741_824.0,
        );
    }

    // The output schema must match what the per-chromosome batch builders emit:
    // extended columns when requested, and index-identity columns only when a
    // distinct index anchor exists. In `Touching` mode any index_targets carries
    // anchors in `variant_ids`; in `WithinSet` mode the all-by-all-among-set case
    // has no anchor (`variant_ids` empty), so it emits no identity columns even
    // under extended metrics — the per-chromosome builder agrees.
    let has_index_identity = config
        .index_targets
        .as_ref()
        .is_some_and(|t| !t.variant_ids.is_empty());
    let emit = EmitOptions {
        extended: config.extended_metrics,
        index_identity: config.extended_metrics && has_index_identity,
    };
    let schema = make_ld_schema_with(config.metrics, emit);
    // The pair report is the largest single file this crate emits — repeated
    // variant-id strings plus float metrics — and it was written uncompressed
    // because the sink hardcoded `None` writer properties. The defaults give it
    // ZSTD-3 with BYTE_STREAM_SPLIT on the metric columns. Passing the options
    // here rather than threading them through `calculate_ld` keeps this tunable
    // in one line without putting a non-`Serialize` type on `LDConfig`.
    //
    // Output shape is chosen once from `partition_shard_rows`: the historical
    // single flat file (`0`), or a `chrom=<C>/part-NNNN.parquet` sharded
    // directory (`> 0`). Both feed the same per-chromosome scan through a
    // `LdPairWriter`, so the pair-emitting code path is identical.
    let output = open_ld_output(
        output_uri,
        Arc::clone(&storage),
        Arc::clone(&schema),
        config.partition_shard_rows,
        config.write_mode,
    )?;

    // A writer that cannot be opened or, crucially, cannot be closed cleanly
    // (in sharded mode a failed close leaves a shard without a valid parquet
    // footer) fails the whole run rather than reporting a spurious success.
    // Per-chromosome *computation* errors are still logged and downgraded to an
    // empty chromosome, preserving prior behavior for partial-input tolerance.
    //
    // Chromosomes run *serially* here (`.iter()`, not `.par_iter()`). The inner
    // pair scan (`scan_interior` / `scan_from_index`) and block decode already
    // saturate the pool from a single chromosome, so cross-chromosome fan-out
    // adds no throughput (measured: concurrent wall on chr20+chr21 ~= sum of
    // solo walls) while each concurrently-scanning chromosome holds its own
    // resident wave, multiplying peak memory by the number of chromosomes in
    // flight (measured +1.85 GB / x1.12 for just two at 452k samples). Serial
    // iteration bounds peak to a single resident wave; the `pool.install`
    // wrapper is retained so layers 2-3 still use the full configured pool.
    // This is scoped to the window reporter; `ld-prune` keeps its
    // cross-chromosome parallelism (its greedy sweep is serial per chromosome).
    let per_chrom_result: io::Result<Vec<(String, ChromCounters, HashSet<String>)>> = pool.install(|| {
        by_chromosome
            .iter()
            .map(|(chrom, chrom_blocks)| -> io::Result<_> {
                empiroar_core::cancel::check_cancelled_io()?;
                let chrom_start = Instant::now();
                // Concrete per-chromosome size as the scan begins: the planned
                // variant count (pre-QC) and its block count. Unlike the
                // work-unit denominator above (an estimated pairwise-comparison
                // upper bound), this is the actual number of variants resident
                // on this chromosome, so operators can see load progress by
                // chromosome rather than only a global percent.
                let chrom_variants: u64 =
                    chrom_blocks.iter().map(|b| b.total_variants as u64).sum();
                log::info!(
                    "LD report: processing chromosome {} ({} variants pre-QC across {} blocks)",
                    chrom,
                    chrom_variants,
                    chrom_blocks.len(),
                );
                let Some(mut writer) = output.chrom_writer(chrom).map_err(|e| {
                    io::Error::new(
                        e.kind(),
                        format!("LD report: error opening writer for chromosome {chrom}: {e}"),
                    )
                })?
                else {
                    return Ok((chrom.clone(), ChromCounters::default(), HashSet::new()));
                };
                let chromosome_result = match index_ids.as_ref() {
                    Some(ids) if within_set => process_chromosome_ld_within_set(
                        chrom,
                        chrom_blocks,
                        total_samples,
                        &config,
                        writer.as_mut(),
                        ids,
                        &progress,
                    ),
                    Some(ids) => process_chromosome_ld_index(
                        chrom,
                        chrom_blocks,
                        total_samples,
                        &config,
                        writer.as_mut(),
                        ids,
                        &progress,
                        budget_bytes,
                    ),
                    None => process_chromosome_ld(
                        chrom,
                        chrom_blocks,
                        total_samples,
                        &config,
                        writer.as_mut(),
                        &progress,
                        budget_bytes,
                    )
                    .map(|counters| (counters, HashSet::new())),
                };
                let (counters, matched) = complete_chromosome(
                    writer,
                    chromosome_result,
                    empiroar_core::cancel::is_cancelled,
                )?
                .unwrap_or_else(|| (ChromCounters::default(), HashSet::new()));
                log::info!(
                    "LD report: chromosome {} input={} qc_pass={} dropped_qc={} pairs={} unique_variants={} comparisons={} r2_bound_skipped={} {} (dense={} fused={} bitset={} sparse={}) in {:.2?}",
                    chrom,
                    counters.input,
                    counters.qc_pass,
                    counters.input.saturating_sub(counters.qc_pass),
                    counters.pairs_emitted,
                    counters.unique_variants.len(),
                    counters.pair_counters.comparisons,
                    counters.r2_bound_skipped,
                    counters.pair_counters.bound,
                    counters.pair_counters.dense_packed_pairs,
                    counters.pair_counters.dense_packed_missing_pairs,
                    counters.pair_counters.bitset_missing_pairs,
                    counters.pair_counters.sparse_pairs,
                    chrom_start.elapsed(),
                );
                Ok((chrom.clone(), counters, matched))
            })
            .collect::<io::Result<Vec<(String, ChromCounters, HashSet<String>)>>>()
    });

    let per_chrom = complete_output(
        output,
        per_chrom_result,
        empiroar_core::cancel::is_cancelled,
    )?;

    // Aggregate the index variants actually seen (resident + QC-passing)
    // across chromosomes before the per-chromosome vector is reordered.
    let mut matched_index_ids: HashSet<String> = HashSet::new();
    for (_, _, matched) in &per_chrom {
        matched_index_ids.extend(matched.iter().cloned());
    }

    let mut ordered: Vec<(String, ChromCounters)> = per_chrom
        .into_iter()
        .map(|(chrom, counters, _)| (chrom, counters))
        .collect();
    ordered.sort_by(|a, b| {
        empiroar_core::chromosome::sort_key(&a.0)
            .cmp(&empiroar_core::chromosome::sort_key(&b.0))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut total = ChromCounters::default();
    // Unique variants are summed per chromosome, not via the merged set:
    // `unique_variants` ordinals are chromosome-local (`interior_base` restarts
    // at 0 per chromosome), so merging sets across chromosomes would collide.
    // Chromosomes are disjoint, so the sum of per-chromosome distinct counts is
    // the genome-wide distinct count.
    let mut total_unique_variants = 0usize;
    let mut per_chromosome = Vec::with_capacity(ordered.len());
    for (chrom, c) in &ordered {
        total.add_counts(c);
        let chrom_unique = c.unique_variants.len();
        total_unique_variants += chrom_unique;
        per_chromosome.push(LdChromosomeStats {
            chromosome: chrom.clone(),
            input: c.input,
            qc_pass: c.qc_pass,
            dropped_qc: c.input.saturating_sub(c.qc_pass),
            pairs_emitted: c.pairs_emitted,
            unique_variants: chrom_unique,
            comparisons: c.pair_counters.comparisons,
            dense_packed_pairs: c.pair_counters.dense_packed_pairs,
            dense_packed_missing_pairs: c.pair_counters.dense_packed_missing_pairs,
            bitset_missing_pairs: c.pair_counters.bitset_missing_pairs,
            sparse_pairs: c.pair_counters.sparse_pairs,
            r2_bound_skipped: c.r2_bound_skipped,
        });
    }
    let total_dropped_qc = total.input.saturating_sub(total.qc_pass);

    let elapsed_seconds = start.elapsed().as_secs_f64();
    log::info!(
        "LD report complete: {} pairs passing gates (window_r2={:?}) across {} distinct variants; input={} qc_pass={} dropped_qc={} ({} comparisons, {} r2_bound_skipped; {}) in {:.2}s -> {}",
        total.pairs_emitted,
        config.window_r2,
        total_unique_variants,
        total.input,
        total.qc_pass,
        total_dropped_qc,
        total.pair_counters.comparisons,
        total.r2_bound_skipped,
        total.pair_counters.bound,
        elapsed_seconds,
        output_uri
    );

    // Reconcile requested vs matched index variants; a requested ID that never
    // appeared is reported (and warned) but does not fail the run.
    let (index_requested, index_matched, index_missing) = match index_ids.as_ref() {
        Some(ids) => {
            let mut missing: Vec<String> = ids
                .iter()
                .filter(|id| !matched_index_ids.contains(*id))
                .cloned()
                .collect();
            missing.sort();
            for id in &missing {
                log::warn!(
                    "LD report: index variant '{id}' not found in input (absent or dropped by QC); skipped"
                );
            }
            (ids.len(), matched_index_ids.len(), missing)
        }
        None => (0, 0, Vec::new()),
    };

    decode_guard.armed = false;
    log_decode_stats(&decode_io_at_start);

    Ok(LdReportSummary {
        window_kb: config.window_kb,
        window_variants: config.ld_window,
        window_r2: config.window_r2,
        window_dprime: config.window_dprime,
        window_dprime_minor: config.window_dprime_minor,
        window_dprime_signed: config.window_dprime_signed,
        metrics: config.metrics,
        dense_fast_path: config.dense_fast_path,
        dense_fast_path_enabled: config.dense_fast_path.is_enabled(),
        pack_mode: config.pack_mode,
        sample_count_for_ld: total_samples,
        total_input: total.input,
        total_dropped_qc,
        total_qc_pass: total.qc_pass,
        total_pairs: total.pairs_emitted,
        total_unique_variants,
        total_comparisons: total.pair_counters.comparisons,
        total_r2_bound_skipped: total.r2_bound_skipped,
        r2_bound_skip,
        index_variants_requested: index_requested,
        index_variants_matched: index_matched,
        index_variants_missing: index_missing,
        per_chromosome,
        elapsed_seconds,
        package_version: empiroar_runtime::package_version().to_string(),
        skipped_partitions,
    })
}

/// Convenience wrapper that opens a `ParquetGenotypeRepository` at the given
/// path (local or `gs://`) and forwards to [`calculate_ld`].
pub fn calculate_ld_from_parquet(
    parquet_dir: &Path,
    mut config: LDConfig,
    output_path: &Path,
) -> io::Result<LdReportSummary> {
    log::info!("LD report from parquet dataset: {}", parquet_dir.display());
    // Before the repository opens. Sharded overwrite deletes `chrom=<C>/`
    // before that chromosome is decoded; single-file overwrite deletes only
    // the file at the output path. A new file inside the dataset is allowed.
    crate::ld_output_policy::refuse_ld_output_overlap(
        &parquet_dir.to_string_lossy(),
        &output_path.to_string_lossy(),
        config.partition_shard_rows > 0,
    )?;
    // A remote dataset open consumes the accepted storage policy (refused
    // by name when nothing was accepted); a local dataset never consults
    // the owner.
    let repo = ParquetGenotypeRepository::new(parquet_dir)
        .map_err(|e| io::Error::other(format!("Failed to open repository: {e}")))?;
    let total_samples = repo.metadata.total_sample_count as u32;
    // Derive the storage contract from the dataset so signed outputs and the
    // `window_dprime_signed` gate are reported against the original ALT allele
    // even when the dataset is minor-allele-encoded. Mirrors the pattern in
    // `empiroar-convert`'s VCF/PLINK export and the GWAS streaming runner.
    config.genotype_coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    let uri = output_path.to_string_lossy();
    // The output backend consumes the same accepted policy — never a
    // policy request of its own.
    let storage = empiroar_storage::create_storage_backend(&uri)
        .map_err(|e| io::Error::other(e.to_string()))?;
    calculate_ld(&repo, total_samples, config, &uri, storage)
}

/// Extract position from variant ID (format like `chr1:12345:A:T`).
///
/// Delegates to the single [`empiroar_core::variant_id::extract_position`]
/// parse contract, widening to `u64` at this boundary. Returns `None` for
/// RSIDs or malformed ids.
pub fn extract_position(variant_id: &str) -> Option<u64> {
    empiroar_core::variant_id::extract_position(variant_id).map(u64::from)
}
