//! Inter-chromosomal pair report.
//!
//! Drives the tranche scan and writes cross-chromosome pairs through the
//! shared output backend. Window fields are ignored, matching
//! [`LDConfig::inter_chrom`].

use std::collections::HashSet;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use arrow::datatypes::Schema;

use crate::ld_prune::PackMode;
use crate::ld_stream::PreparedVariant;
use crate::sharded_sink::{append_output_batch, LdPairWriter};
use empiroar_genotype_io::genetic_entity_repo::{BlockPlanRequest, GenotypeRepository};

use super::config::{EmitGates, LDConfig, LdMetrics};
use super::plan::{
    claim_ld_chromosomes_before_read, ld_plan_chromosomes, planning_selection_plan,
    LD_BLOCK_VARIANTS,
};
use super::writer::{
    build_pair_metric_batch_split, complete_chromosome, complete_output, compute_pair_metrics_icld,
    make_ld_schema_with, open_ld_output, referenced_signs, EmitOptions, InterPairMetric,
    LdChromosomeStats, LdOutput, LdReportSummary,
};
use super::{describe_variant_qc, sample_decode_scope};

/// Streaming sink for the inter-chromosomal report: appends emitted pairs to a
/// per-`variant1`-chromosome writer while the tranche driver holds only two
/// tranches of genotypes resident.
///
/// It borrows the shared [`LdOutput`] for its lifetime (`'a`) and opens each
/// chromosome's writer lazily on the first non-empty tranche pair, so a
/// chromosome that emits nothing produces no shard. The per-chromosome pair /
/// distinct-endpoint tallies are accumulated here (keyed by chromosome-local
/// index, which is unique per variant so the distinct count matches the
/// resident implementation) and drained into the run summary once the scan
/// finishes.
pub(super) struct ReportSink<'a> {
    output: &'a LdOutput,
    schema: Arc<Schema>,
    metrics: LdMetrics,
    emit: EmitOptions,
    /// Label of the chromosome currently being emitted (for lazy writer open).
    cur_label: String,
    /// The open writer for the current chromosome, if any pairs have landed.
    ///
    /// Behind a `Mutex` because stripes emit concurrently and the writer is
    /// opened lazily on the first row that lands. `ParallelParquetSink` has its
    /// own internal lock, but `RollingShardWriter` is `Send` and not `Sync`, so
    /// this lock is what makes the sharded output path safe.
    writer: Mutex<Option<Box<dyn LdPairWriter + Send + 'a>>>,
    /// Per-chromosome tallies, locked once per flush rather than per row.
    tallies: Mutex<ReportTallies>,
    /// QC-passing candidate IDs, for allowlist reconciliation. Only populated
    /// when an allowlist is in play; otherwise there is nothing to reconcile
    /// against and holding every ID would be `O(N)` for no reason.
    matched: HashSet<String>,
    track_matched: bool,
}

/// Per-chromosome pair and distinct-endpoint tallies.
struct ReportTallies {
    pairs_by_chrom: Vec<usize>,
    unique_by_chrom: Vec<HashSet<u64>>,
}

/// The per-chromosome tallies drained from a [`ReportSink`] after the scan.
struct ReportStats {
    pairs_by_chrom: Vec<usize>,
    unique_by_chrom: Vec<HashSet<u64>>,
    matched: HashSet<String>,
}

impl<'a> ReportSink<'a> {
    fn new(
        output: &'a LdOutput,
        schema: Arc<Schema>,
        metrics: LdMetrics,
        emit: EmitOptions,
        n_chrom: usize,
        track_matched: bool,
    ) -> Self {
        Self {
            output,
            schema,
            metrics,
            emit,
            cur_label: String::new(),
            writer: Mutex::new(None),
            tallies: Mutex::new(ReportTallies {
                pairs_by_chrom: vec![0usize; n_chrom],
                unique_by_chrom: vec![HashSet::new(); n_chrom],
            }),
            matched: HashSet::new(),
            track_matched,
        }
    }

    fn into_stats(self) -> ReportStats {
        let tallies = self.tallies.into_inner().expect("report tallies");
        ReportStats {
            pairs_by_chrom: tallies.pairs_by_chrom,
            unique_by_chrom: tallies.unique_by_chrom,
            matched: self.matched,
        }
    }
}

impl<'a> crate::inter_chrom::PairEmitter<InterPairMetric> for ReportSink<'a> {
    fn emit(
        &self,
        event: &crate::inter_chrom::TranchePairEvent,
        a_tile: &[PreparedVariant],
        b_tile: &[PreparedVariant],
        rows: &[(u32, u32, InterPairMetric)],
    ) -> io::Result<()> {
        if rows.is_empty() {
            return Ok(());
        }

        // Attribute pairs to `variant1`'s chromosome and tally distinct
        // endpoints per chromosome. `(tranche, local)` already identifies a
        // variant uniquely *within* one chromosome, so a per-chromosome tally
        // needs no global `seq` base and nothing here waits for the pass to
        // finish.
        {
            let mut tallies = self.tallies.lock().expect("report tallies");
            tallies.pairs_by_chrom[event.a_idx] += rows.len();
            for &(a_local, b_local, _) in rows {
                tallies.unique_by_chrom[event.a_idx]
                    .insert(event.a_ref(a_local).within_chrom_key());
                tallies.unique_by_chrom[event.b_idx]
                    .insert(event.b_ref(b_local).within_chrom_key());
            }
        }

        // Build the batch in the worker, before taking the writer lock. This
        // is the expensive half — string materialization and column assembly —
        // and doing it under the lock would serialize every stripe behind it.
        let batch = build_pair_metric_batch_split(
            &self.schema,
            a_tile,
            b_tile,
            rows,
            self.metrics,
            self.emit,
        )?;
        if empiroar_core::cancel::is_cancelled() {
            return Err(empiroar_core::cancel::cancelled_io());
        }

        let mut slot = self.writer.lock().expect("report writer");
        if slot.is_none() {
            *slot = Some(
                self.output
                    .chrom_writer(&self.cur_label)
                    .map_err(|e| {
                        io::Error::new(
                            e.kind(),
                            format!(
                                "LD report: error opening writer for chromosome {}: {e}",
                                self.cur_label
                            ),
                        )
                    })?
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::AlreadyExists,
                            format!(
                                "LD report: chromosome {} already written (append-skip-existing)",
                                self.cur_label
                            ),
                        )
                    })?,
            );
        }
        let writer = slot.as_mut().expect("writer opened above");
        append_output_batch(writer.as_mut(), &batch)
    }
}

impl<'a> crate::inter_chrom::CrossChromSink<InterPairMetric> for ReportSink<'a> {
    fn begin_chrom(&mut self, _a_idx: usize, label: &str) -> io::Result<()> {
        self.cur_label = label.to_string();
        debug_assert!(
            self.writer.get_mut().expect("report writer").is_none(),
            "previous chromosome writer not closed"
        );
        Ok(())
    }

    fn on_variant(&mut self, _at: &crate::inter_chrom::TrancheRef, variant: &PreparedVariant) {
        if self.track_matched {
            self.matched.insert(variant.genotype.variant_id.clone());
        }
    }

    fn end_chrom(&mut self, _a_idx: usize, chrom_result: io::Result<()>) -> io::Result<()> {
        match self.writer.get_mut().expect("report writer").take() {
            Some(writer) => {
                complete_chromosome(writer, chrom_result, empiroar_core::cancel::is_cancelled)?;
                Ok(())
            }
            // No pairs landed on this chromosome, so no writer was opened;
            // surface the chromosome's processing result directly.
            None => chrom_result,
        }
    }
}

/// Inter-chromosomal (ICLD) variant of [`calculate_ld`]. See
/// [`LDConfig::inter_chrom`].
///
/// Emits every pair whose two variants are on **different** chromosomes and
/// clear the r²/D' emit gate. The per-chromosome window machinery is bypassed
/// in favor of a bounded-memory **tranche-streaming** scan
/// ([`crate::inter_chrom`]): candidates are cut into chromosome-major tranches,
/// and the outer loop over `variant1`'s (earlier) chromosome holds one tranche
/// resident while the later chromosomes' tranches are decoded on demand and
/// streamed past it. Peak genotype residency is therefore two tranches,
/// independent of the candidate count `N`; only the output file grows with the
/// result. An optional `index_targets` union restricts the candidate panel (the
/// motivating WGR-panel prep use case). The `window_kb` / `ld_window` fields and
/// any `index_targets.region` are ignored. Output shape (single file or
/// `chrom=<C>/part-NNNN.parquet` shards keyed on `variant1`'s chromosome) and
/// the pairs schema are identical to the window report, so the same downstream
/// readers apply.
pub(super) fn calculate_ld_inter_chrom(
    repo: &dyn GenotypeRepository,
    repo_total_samples: u32,
    config: &LDConfig,
    output_uri: &str,
    storage: Arc<dyn empiroar_storage::StorageBackend>,
) -> io::Result<LdReportSummary> {
    use crate::inter_chrom::{
        plan_inter_chrom_tiles, resolve_memory_plan, stream_cross_chrom_tiles,
        CachingTrancheSource, PlanTrancheDecoder, TrancheDecodeCtx,
    };

    let start = Instant::now();
    let metrics = config.metrics;
    let r2_bound_skip = config.effective_r2_bound_skip();

    let dense_on = config.dense_fast_path.is_enabled();
    // ICLD always packs every QC-passing variant when dense is on.
    // `--ld-pack-mode gated` would skip common SNPs below the 4096-carrier
    // cutoff, which at modest N (e.g. 5k samples) is every SNP.
    if dense_on && config.pack_mode == PackMode::Gated {
        log::debug!(
            "--ld-pack-mode gated is ignored under --inter-chrom; packing every QC-passing variant"
        );
    }
    let pack_gated = false;
    let logged_pack_mode = if dense_on {
        PackMode::All
    } else {
        config.pack_mode
    };

    log::info!(
        "LD report (inter-chromosomal): window ignored; window_r2={:?} metrics={:?} r2_bound_skip={} dense_fast_path={:?} pack_mode={:?}",
        config.window_r2,
        metrics,
        r2_bound_skip,
        config.dense_fast_path,
        logged_pack_mode,
    );
    log::info!(
        "LD report: variant QC filter {}",
        describe_variant_qc(&config.variant_qc)
    );

    // Candidate allowlist: the union of index anchors + set members, when a
    // target set was supplied. In inter-chromosomal mode there is no window and
    // no index-vs-set restriction; the union bounds the cross-product to a
    // candidate panel (the motivating WGR-panel prep use case).
    let allowlist: Option<HashSet<String>> = config.index_targets.as_ref().map(|t| {
        t.variant_ids
            .iter()
            .chain(t.set_ids.iter())
            .cloned()
            .collect()
    });

    // Plan blocks against the *candidate* universe, not the whole dataset. The
    // allowlist above is that universe on this path — every decode below passes
    // it (`TrancheDecodeCtx::allowlist`) and a non-allowlisted variant never
    // enters the scan — so both pruning dimensions of the plan apply: the
    // position map skips whole files and row groups holding no candidate, and
    // the id set is pushed down as a parquet `RowFilter` so a selected row group
    // materializes the heavy `genotypes` blob only for candidate rows. Handing
    // over only `target_chromosomes` planned the entire dataset and filtered
    // after the fact: a 30-variant panel over a 3-chromosome, 122,880-variant
    // fixture selected 15/15 files and 123/123 row groups.
    let (target_chroms, skipped_partitions) =
        ld_plan_chromosomes(repo, config, storage.as_ref(), output_uri)?;
    claim_ld_chromosomes_before_read(storage.as_ref(), output_uri, config, target_chroms.as_ref())?;
    let planning_plan = planning_selection_plan(target_chroms.as_ref(), allowlist.as_ref());
    let decode_scope = sample_decode_scope(repo, config.sample_ids.as_deref());
    // `row_group_aligned` is what makes that `RowFilter` actually apply: pushdown
    // is legal only for a segment covering a whole row group, because a partial
    // segment is served by slicing the decoded rows and a filter that removes
    // rows breaks that arithmetic (see `BlockPlanRequest::row_group_aligned`).
    // Safe here because a block on this path is a pure decode unit — tranche
    // planning cuts on whole blocks and nothing reads `total_variants` or
    // `global_start_snp` as an exact quantity. Only enabled alongside the id
    // pushdown, so a panel-less run keeps its historical block formation.
    let mut request = BlockPlanRequest::new(LD_BLOCK_VARIANTS)
        .row_group_aligned(allowlist.is_some())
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

    let mut blocks = repo
        .plan_blocks(&request)
        .map_err(|e| io::Error::other(format!("plan_blocks failed: {e}")))?;
    if !config.target_chromosomes.is_empty() {
        let filter: HashSet<&str> = config
            .target_chromosomes
            .iter()
            .map(String::as_str)
            .collect();
        blocks.retain(|b| filter.contains(b.chromosome.as_str()));
    }

    // Plan chromosome-major tranches whose size keeps peak genotype residency
    // under the configured (or auto) memory budget regardless of the candidate
    // count. The block size `blocks` was planned with is the finest granularity
    // a tranche boundary can land on, so the memory plan has to be told about it.
    let memory = resolve_memory_plan(
        total_samples,
        dense_on,
        LD_BLOCK_VARIANTS,
        config.icld_mem_budget_mib,
    );
    let plan = plan_inter_chrom_tiles(&blocks, memory.tranche_variants);
    let n_chrom = plan.len();

    let ctx = TrancheDecodeCtx {
        qc: &config.variant_qc,
        total_samples,
        allowlist: allowlist.as_ref(),
        dense_on,
        pack_gated,
    };

    let source = CachingTrancheSource::new(
        PlanTrancheDecoder::new(&plan, ctx),
        memory.cache_bytes,
        memory.per_variant_bytes,
    );

    let track_matched = allowlist.is_some();
    // `resolve_memory_plan` already logged the tranche size, residency and
    // cache reservation, so this line carries only what it does not know.
    log::info!("LD report (inter-chromosomal): scanning {n_chrom} chromosomes");

    let gates = EmitGates::from_config(config);
    let need_signed = config.extended_metrics || gates.needs_signed();
    let need_minor = config.extended_metrics || gates.window_dprime_minor.is_some();
    let coding = config.genotype_coding;
    let r2_skip_threshold = gates.r2_skip_threshold();

    // Output. The schema matches the window report; inter-chromosomal mode
    // carries no index-identity columns (there is no anchor endpoint), so the
    // classic (non-indexed) batch builder applies.
    let emit = EmitOptions {
        extended: config.extended_metrics,
        index_identity: false,
    };
    let schema = make_ld_schema_with(metrics, emit);
    let output = open_ld_output(
        output_uri,
        Arc::clone(&storage),
        Arc::clone(&schema),
        config.partition_shard_rows,
        config.write_mode,
    )?;

    let map_pair = |vi: &PreparedVariant, vj: &PreparedVariant| -> Option<InterPairMetric> {
        let (r2, d_prime, stored_sign) =
            compute_pair_metrics_icld(vi, vj, total_samples, metrics, need_signed);
        let (alt_sign, minor_sign, aaf1, aaf2) =
            referenced_signs(stored_sign, vi, vj, total_samples, coding, need_minor);
        if !gates.emit(r2, d_prime, alt_sign, minor_sign) {
            return None;
        }
        Some(InterPairMetric {
            r2,
            d_prime,
            sign: alt_sign,
            minor_sign,
            aaf1,
            aaf2,
        })
    };

    // Drive the streaming scan through the report sink, then finalize the
    // backend. The sink borrows `output` for the scan; draining its stats
    // releases that borrow before `complete_output` consumes `output`.
    let mut sink = ReportSink::new(
        &output,
        Arc::clone(&schema),
        metrics,
        emit,
        n_chrom,
        track_matched,
    );
    let scan_result = stream_cross_chrom_tiles(
        &plan,
        &source,
        total_samples,
        r2_bound_skip,
        r2_skip_threshold,
        map_pair,
        &mut sink,
    );
    // Draining the sink's stats releases its borrow of `output` before
    // `complete_output` consumes it. The universe counts ride through as part
    // of the scan's result, so they exist exactly when the scan succeeded.
    let ReportStats {
        pairs_by_chrom,
        unique_by_chrom,
        matched,
    } = sink.into_stats();
    let (totals, counts) =
        complete_output(output, scan_result, empiroar_core::cancel::is_cancelled)?;
    log::info!(
        "LD report (inter-chromosomal): {} candidate variants ({} pre-QC)",
        counts.total_qc_pass(),
        counts.total_input(),
    );

    // Per-chromosome summary: pairs are attributed to `variant1`'s chromosome.
    // Genome-wide kernel-routing counters live only in the run totals (a pair
    // spans two chromosomes, so a per-chromosome breakdown would double count).
    // Chromosomes are disjoint, so the genome-wide distinct count is the sum of
    // per-chromosome distinct endpoint counts.
    let total_unique_variants: usize = unique_by_chrom.iter().map(HashSet::len).sum();
    let total_pairs: usize = pairs_by_chrom.iter().sum();

    // The plan is already in canonical chromosome-sort order, so the
    // per-chromosome vector is emitted sorted without a re-sort.
    let per_chromosome: Vec<LdChromosomeStats> = (0..n_chrom)
        .map(|k| LdChromosomeStats {
            chromosome: plan[k].label.clone(),
            input: counts.chrom_input(k),
            qc_pass: counts.chrom_qc_pass(k),
            dropped_qc: counts
                .chrom_input(k)
                .saturating_sub(counts.chrom_qc_pass(k)),
            pairs_emitted: pairs_by_chrom[k],
            unique_variants: unique_by_chrom[k].len(),
            comparisons: 0,
            dense_packed_pairs: 0,
            dense_packed_missing_pairs: 0,
            bitset_missing_pairs: 0,
            sparse_pairs: 0,
            r2_bound_skipped: 0,
        })
        .collect();

    let total_input = counts.total_input();
    let total_qc_pass = counts.total_qc_pass();
    let total_dropped_qc = total_input.saturating_sub(total_qc_pass);

    let (index_requested, index_matched, index_missing) = match &allowlist {
        Some(ids) => {
            let mut missing: Vec<String> = ids
                .iter()
                .filter(|id| !matched.contains(id.as_str()))
                .cloned()
                .collect();
            missing.sort();
            for id in &missing {
                log::warn!(
                    "LD report (inter-chromosomal): candidate variant '{id}' not found in input (absent or dropped by QC); skipped"
                );
            }
            (ids.len(), ids.len() - missing.len(), missing)
        }
        None => (0, 0, Vec::new()),
    };

    let elapsed_seconds = start.elapsed().as_secs_f64();
    log::info!(
        "LD report (inter-chromosomal) complete: {} cross-chromosome pairs passing gates across {} distinct variants; input={} qc_pass={} dropped_qc={} ({} comparisons, {} r2_bound_skipped) in {:.2}s -> {}",
        total_pairs,
        total_unique_variants,
        total_input,
        total_qc_pass,
        total_dropped_qc,
        totals.counters.comparisons,
        totals.r2_bound_skipped,
        elapsed_seconds,
        output_uri
    );

    Ok(LdReportSummary {
        window_kb: config.window_kb,
        window_variants: config.ld_window,
        window_r2: config.window_r2,
        window_dprime: config.window_dprime,
        window_dprime_minor: config.window_dprime_minor,
        window_dprime_signed: config.window_dprime_signed,
        metrics,
        dense_fast_path: config.dense_fast_path,
        dense_fast_path_enabled: config.dense_fast_path.is_enabled(),
        pack_mode: config.pack_mode,
        sample_count_for_ld: total_samples,
        total_input,
        total_dropped_qc,
        total_qc_pass,
        total_pairs,
        total_unique_variants,
        total_comparisons: totals.counters.comparisons,
        total_r2_bound_skipped: totals.r2_bound_skipped,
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
