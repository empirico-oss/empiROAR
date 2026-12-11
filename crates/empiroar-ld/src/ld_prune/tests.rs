//! In-crate unit tests for the LD-prune strategies.
//!
//! These tests inject an in-memory [`VariantSource`] into the production
//! strategy code (`greedy_lazy::scan_prepared` and
//! `two_phase::scan_prepared`), so we exercise the **real** algorithm on
//! hand-built genotypes without the parquet read path. The parquet-driven
//! end-to-end coverage lives in
//! [crates/empiroar/tests/storage/ld_prune_test.rs](../../../tests/storage/ld_prune_test.rs).

use std::collections::HashSet;
use std::sync::Arc;

use croaring::Bitmap;

use crate::packed_dense::pack;
use crate::parquet_ld::extract_position;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;

use super::kernel::{evaluate_variant_qc_reindexed, QcDecision};
use super::model::{ChromContext, ChromosomePruneResult, PreparedVariant, VariantSource};
use super::resolve::ClusterRecord;
use super::{greedy_lazy, two_phase, ChromosomeStats, R2BoundSkip};

// ---------- genotype builders ----------

fn bitmap_from(samples: &[u32]) -> Bitmap {
    let mut bm = Bitmap::new();
    for &s in samples {
        bm.add(s);
    }
    bm
}

fn variant(id: &str, hets: &[u32], alt: &[u32], miss: &[u32]) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(id.to_string());
    g.hets = bitmap_from(hets);
    g.encoded_homs = bitmap_from(alt);
    g.missings = bitmap_from(miss);
    g
}

// ---------- in-memory VariantSource ----------

/// Test-only source: prebuilt genotype chunks fed through the same
/// "intra-block sort + QC + monotonic seq" pipeline as production. We
/// never re-implement the strategy inner loop; we just provide variants.
struct InMemorySource {
    prepared: std::vec::IntoIter<PreparedVariant>,
    stats: ChromosomeStats,
}

impl InMemorySource {
    fn build(
        chunks: Vec<Vec<ETXRoaringGenotype>>,
        qc: &SampleSetVariantQcConfig,
        total_samples: u32,
    ) -> Self {
        Self::build_with_dense(chunks, qc, total_samples, false)
    }

    /// Build the in-memory source while optionally packing dense
    /// missing-free variants into [`crate::packed_dense::PackedPlanes`].
    /// The bit-equality tests sweep both modes against the canonical
    /// croaring kernel.
    fn build_with_dense(
        chunks: Vec<Vec<ETXRoaringGenotype>>,
        qc: &SampleSetVariantQcConfig,
        total_samples: u32,
        dense_fast_path_on: bool,
    ) -> Self {
        let mut prepared: Vec<PreparedVariant> = Vec::new();
        let mut stats = ChromosomeStats::default();
        for chunk in chunks {
            let mut block: Vec<(u64, ETXRoaringGenotype)> = chunk
                .into_iter()
                .map(|g| (extract_position(&g.variant_id).unwrap_or(0), g))
                .collect();
            block.sort_by_key(|(p, _)| *p);
            for (position, genotype) in block {
                stats.input += 1;
                let (maf, aggs) = match evaluate_variant_qc_reindexed(qc, &genotype, total_samples)
                {
                    QcDecision::Pass { maf, aggs } => {
                        stats.qc_pass += 1;
                        (maf, aggs)
                    }
                    QcDecision::Fail => continue,
                };
                // Mirror production (`source.rs` Pass-2): pack EVERY
                // variant when the dense fast path is on, not just dense
                // ones, so has-missing pairs (incl. sparse) can take the
                // fused kernel. The per-pair dispatch still keeps sparse
                // no-missing pairs on croaring.
                let planes = if dense_fast_path_on {
                    stats.dense_packed_variants += 1;
                    Some(Arc::new(pack(&genotype, total_samples)))
                } else {
                    None
                };
                // Mirror production (`source.rs` Pass-2): build a dense
                // missings bitset for the bitset-missing fast path when
                // the variant carries enough missingness. Exercises the
                // new routing in the greedy==parallel equality sweep.
                let is_sparse =
                    aggs.het_ct + aggs.alt_ct < crate::packed_dense::DENSE_PACK_THRESHOLD;
                let (miss_bitset, carrier_idx) = if dense_fast_path_on
                    && is_sparse
                    && crate::packed_dense::should_build_miss_bitset(aggs.miss_ct)
                {
                    stats.miss_bitset_variants += 1;
                    (
                        genotype.missings.to_bitset().map(Arc::new),
                        Some(Arc::new(
                            crate::packed_dense::CarrierIndices::from_genotype(&genotype),
                        )),
                    )
                } else {
                    (None, None)
                };
                let seq = prepared.len();
                prepared.push(PreparedVariant {
                    genotype,
                    position,
                    maf,
                    seq,
                    aggs,
                    planes,
                    miss_bitset,
                    carrier_idx,
                });
            }
        }
        Self {
            prepared: prepared.into_iter(),
            stats,
        }
    }
}

impl VariantSource for InMemorySource {
    fn next_prepared(&mut self) -> Option<PreparedVariant> {
        self.prepared.next()
    }

    fn stats(&self) -> ChromosomeStats {
        self.stats.clone()
    }
}

/// Build a `ChromContext` over an empty blocks slice; strategies never
/// dereference `blocks` once they have an explicit source.
fn ctx<'a>(
    qc: &'a SampleSetVariantQcConfig,
    allowlist: Option<&'a HashSet<String>>,
    total_samples: u32,
    r2_threshold: f64,
    window_kb: u32,
    window_variants: usize,
) -> ChromContext<'a> {
    ctx_with_dense(
        qc,
        allowlist,
        total_samples,
        r2_threshold,
        window_kb,
        window_variants,
        false,
    )
}

fn ctx_with_dense<'a>(
    qc: &'a SampleSetVariantQcConfig,
    allowlist: Option<&'a HashSet<String>>,
    total_samples: u32,
    r2_threshold: f64,
    window_kb: u32,
    window_variants: usize,
    dense_fast_path_on: bool,
) -> ChromContext<'a> {
    static EMPTY_BLOCKS: &[&BlockMetadata] = &[];
    ChromContext {
        chrom: "chr1",
        blocks: EMPTY_BLOCKS,
        total_samples_for_ld: total_samples,
        qc,
        r2_threshold,
        window_kb,
        window_variants,
        allowlist,
        // In-crate strategy tests inject a `VariantSource` directly and
        // never construct a `BlockDecodingSource` from the context, so
        // `prefetch_depth` is irrelevant here.
        prefetch_depth: 0,
        // Strategy tests inject a `VariantSource` directly, so the decode
        // width never reaches a `PrefetchingBlockSource`; value is moot.
        decode_width: 0,
        trace: None,
        dense_fast_path_on,
        // These strategy tests inject a `VariantSource` directly and never
        // run `prepare_block_variants`, so the packing-mode knob has no
        // effect here; default to the production `PackMode::All`.
        pack_gated: false,
        r2_bound_skip: R2BoundSkip::Exact,
    }
}

// ---------- compact comparable view of a result ----------

#[derive(Debug, Default, PartialEq)]
struct PruneOutput {
    kept_ids: Vec<String>,
    pruned_ids: Vec<String>,
    cluster_pairs: Vec<(String, String)>,
}

impl From<ChromosomePruneResult> for PruneOutput {
    fn from(r: ChromosomePruneResult) -> Self {
        Self {
            kept_ids: r.kept.into_iter().map(|k| k.variant_id).collect(),
            pruned_ids: r.pruned.into_iter().map(|p| p.variant_id).collect(),
            cluster_pairs: r
                .clusters
                .into_iter()
                .map(|c| (c.representative_id, c.clustered_id))
                .collect(),
        }
    }
}

fn run_greedy(
    chunks: Vec<Vec<ETXRoaringGenotype>>,
    qc: &SampleSetVariantQcConfig,
    total_samples: u32,
    r2_threshold: f64,
    window_kb: u32,
    window_variants: usize,
) -> PruneOutput {
    let mut source = InMemorySource::build(chunks, qc, total_samples);
    let context = ctx(
        qc,
        None,
        total_samples,
        r2_threshold,
        window_kb,
        window_variants,
    );
    PruneOutput::from(greedy_lazy::scan_prepared(&context, &mut source))
}

fn run_parallel(
    chunks: Vec<Vec<ETXRoaringGenotype>>,
    qc: &SampleSetVariantQcConfig,
    total_samples: u32,
    r2_threshold: f64,
    window_kb: u32,
    window_variants: usize,
    batch_size: usize,
) -> PruneOutput {
    let mut source = InMemorySource::build(chunks, qc, total_samples);
    let context = ctx(
        qc,
        None,
        total_samples,
        r2_threshold,
        window_kb,
        window_variants,
    );
    PruneOutput::from(two_phase::scan_prepared(&context, &mut source, batch_size))
}

// ---------- algorithm tests (greedy as the spec) ----------

#[test]
fn qc_short_circuit_below_min_mac_blocks_entry() {
    let v1 = variant("chr1:1000:A:T", &[0, 1], &[2], &[]);
    let v2 = variant(
        "chr1:2000:A:T",
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        &[10, 11, 12, 13, 14],
        &[],
    );
    let qc = SampleSetVariantQcConfig {
        min_mac: Some(10),
        ..Default::default()
    };
    let out = run_greedy(vec![vec![v1, v2]], &qc, 100, 0.1, 1_000_000, 1024);
    assert_eq!(out.kept_ids, vec!["chr1:2000:A:T".to_string()]);
    assert!(out.pruned_ids.is_empty());
}

#[test]
fn tie_break_keeps_higher_maf_and_breaks_ties_by_position() {
    let support: Vec<u32> = (0..30).collect();
    let qc = SampleSetVariantQcConfig::default();
    let v_a = variant("chr1:1000:A:T", &[], &support, &[]);
    let v_b = variant("chr1:1500:A:T", &[], &support, &[]);
    let out = run_greedy(vec![vec![v_a, v_b]], &qc, 100, 0.1, 1_000_000, 1024);
    assert_eq!(out.kept_ids, vec!["chr1:1000:A:T".to_string()]);

    let v_low = variant("chr1:1000:A:T", &[], &(0..10).collect::<Vec<_>>(), &[]);
    let v_high = variant("chr1:1500:A:T", &[], &(0..30).collect::<Vec<_>>(), &[]);
    let out = run_greedy(vec![vec![v_low, v_high]], &qc, 100, 0.1, 1_000_000, 1024);
    assert_eq!(out.kept_ids, vec!["chr1:1500:A:T".to_string()]);
}

#[test]
fn window_kb_excludes_far_pairs() {
    let support: Vec<u32> = (0..30).collect();
    let v_a = variant("chr1:1000:A:T", &[], &support, &[]);
    let v_b = variant("chr1:20001000:A:T", &[], &support, &[]);
    let qc = SampleSetVariantQcConfig::default();
    let out = run_greedy(vec![vec![v_a, v_b]], &qc, 100, 0.1, 1_000, 1024);
    assert_eq!(out.kept_ids.len(), 2);
}

#[test]
fn window_variants_caps_lookback() {
    let support: Vec<u32> = (0..30).collect();
    let variants: Vec<_> = (0..5)
        .map(|i| variant(&format!("chr1:{}:A:T", 1000 + i * 100), &[], &support, &[]))
        .collect();
    let qc = SampleSetVariantQcConfig::default();
    let out = run_greedy(vec![variants], &qc, 100, 0.1, 1_000_000, 2);
    assert_eq!(
        out.kept_ids,
        vec!["chr1:1000:A:T".to_string(), "chr1:1300:A:T".to_string()]
    );
    assert_eq!(out.pruned_ids.len(), 3);
}

#[test]
fn cluster_chain_resolves_to_final_representative() {
    let v_low = variant("chr1:1000:A:T", &[], &(0..10).collect::<Vec<_>>(), &[]);
    let v_med = variant("chr1:1100:A:T", &[], &(0..20).collect::<Vec<_>>(), &[]);
    let v_high = variant("chr1:1200:A:T", &[], &(0..30).collect::<Vec<_>>(), &[]);
    let qc = SampleSetVariantQcConfig::default();
    let out = run_greedy(
        vec![vec![v_low, v_med, v_high]],
        &qc,
        100,
        0.1,
        1_000_000,
        1024,
    );
    assert_eq!(out.kept_ids, vec!["chr1:1200:A:T".to_string()]);
    assert_eq!(out.pruned_ids.len(), 2);
    for (rep, _) in &out.cluster_pairs {
        assert_eq!(rep, "chr1:1200:A:T");
    }
}

// ---------- parallel-vs-greedy equality sweep ----------

fn sweep_chunks() -> Vec<(&'static str, Vec<Vec<ETXRoaringGenotype>>)> {
    let supports: Vec<Vec<u32>> = (0..10).map(|i| (0..(10 + i * 2)).collect()).collect();
    let mut all: Vec<ETXRoaringGenotype> = Vec::new();
    for group in 0..10 {
        for offset in 0..3 {
            let pos = group * 10_000 + offset * 100;
            let id = format!("chr1:{pos}:A:T");
            all.push(variant(&id, &[], &supports[group as usize], &[]));
        }
    }

    let single = vec![all.clone()];
    let split_3 = {
        let chunk = all.len() / 3;
        let mut out: Vec<Vec<ETXRoaringGenotype>> = Vec::new();
        let mut cur: Vec<ETXRoaringGenotype> = Vec::new();
        for (i, v) in all.iter().cloned().enumerate() {
            cur.push(v);
            if (i + 1) % chunk == 0 {
                out.push(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        out
    };
    let split_singletons: Vec<Vec<ETXRoaringGenotype>> = all.into_iter().map(|v| vec![v]).collect();
    vec![
        ("single_chunk", single),
        ("three_chunks", split_3),
        ("singleton_chunks", split_singletons),
    ]
}

#[test]
fn parallel_matches_greedy_across_sweeps() {
    let total_samples = 100u32;
    let qc = SampleSetVariantQcConfig::default();
    let batch_sizes = [2usize, 7, 1024];
    let r2_levels = [0.2f64, 0.5, 0.9];
    let windows = [
        (1_000u32, 1024usize), // kb-binding
        (1_000_000, 2),        // count-binding
        (1_000_000, 1024),     // neither binds
    ];

    for (label, chunks) in sweep_chunks() {
        for &r2 in &r2_levels {
            for (window_kb, window_variants) in windows {
                let greedy = run_greedy(
                    chunks.clone(),
                    &qc,
                    total_samples,
                    r2,
                    window_kb,
                    window_variants,
                );
                for &batch_size in &batch_sizes {
                    let parallel = run_parallel(
                        chunks.clone(),
                        &qc,
                        total_samples,
                        r2,
                        window_kb,
                        window_variants,
                        batch_size,
                    );
                    assert_eq!(
                        greedy, parallel,
                        "mismatch label={label} r2={r2} window_kb={window_kb} window_variants={window_variants} batch={batch_size}",
                    );
                }
            }
        }
    }
}

/// Drain an [`InMemorySource`] into the prepared-variant vector that the
/// tiling engine would hold resident, so a slice scan can run over it.
fn collect_prepared(
    chunks: Vec<Vec<ETXRoaringGenotype>>,
    qc: &SampleSetVariantQcConfig,
    total_samples: u32,
) -> Vec<PreparedVariant> {
    let mut source = InMemorySource::build(chunks, qc, total_samples);
    let mut out = Vec::new();
    while let Some(pv) = source.next_prepared() {
        out.push(pv);
    }
    out
}

/// ISOLATION TEST for the tiling engine's core: `scan_core_slice` (borrowed
/// resident slice) must make byte-identical decisions to the streaming
/// greedy `scan_core` GIVEN THE SAME variants. This is independent of any
/// tiling/halo/verification logic — if it fails, the tiling path can never
/// pass boundary verification and would always fall back to greedy.
#[test]
fn scan_core_slice_matches_greedy_core_across_sweeps() {
    let total_samples = 100u32;
    let qc = SampleSetVariantQcConfig::default();
    let r2_levels = [0.2f64, 0.5, 0.9];
    let windows = [(1_000u32, 1024usize), (1_000_000, 2), (1_000_000, 1024)];

    for (label, chunks) in sweep_chunks() {
        for &r2 in &r2_levels {
            for (window_kb, window_variants) in windows {
                let mut context = ctx(&qc, None, total_samples, r2, window_kb, window_variants);
                // Tiling core (`scan_core_slice`) does not apply the r² bound skip;
                // turn it off here so comparison counts match the slice path.
                context.r2_bound_skip = R2BoundSkip::Off;

                let mut source = InMemorySource::build(chunks.clone(), &qc, total_samples);
                let greedy = greedy_lazy::scan_core(&context, &mut source);

                let prepared = collect_prepared(chunks.clone(), &qc, total_samples);
                let slice = greedy_lazy::scan_core_slice(&context, &prepared);

                assert_eq!(
                    greedy.alive, slice.alive,
                    "alive mismatch label={label} r2={r2} wkb={window_kb} wv={window_variants}",
                );
                assert_eq!(
                    greedy.comparisons, slice.comparisons,
                    "comparisons mismatch label={label} r2={r2} wkb={window_kb} wv={window_variants}",
                );
                let g_clusters: Vec<(&str, f64)> = greedy
                    .clusters
                    .iter()
                    .map(|e| (e.clustered_id.as_str(), e.r2_at_removal))
                    .collect();
                let s_clusters: Vec<(&str, f64)> = slice
                    .clusters
                    .iter()
                    .map(|e| (e.clustered_id.as_str(), e.r2_at_removal))
                    .collect();
                assert_eq!(
                    g_clusters, s_clusters,
                    "cluster-edge mismatch label={label} r2={r2} wkb={window_kb} wv={window_variants}",
                );
            }
        }
    }
}

/// Run an engine using the dense-fast-path variant of the source +
/// context, so dense missing-free variants take the packed-plane kernel.
/// Identical signature to [`run_greedy`] / [`run_parallel`] otherwise.
fn run_engine_with_dense(
    chunks: Vec<Vec<ETXRoaringGenotype>>,
    qc: &SampleSetVariantQcConfig,
    total_samples: u32,
    r2_threshold: f64,
    window_kb: u32,
    window_variants: usize,
    use_parallel: bool,
    batch_size: usize,
    dense_fast_path_on: bool,
) -> PruneOutput {
    let mut source =
        InMemorySource::build_with_dense(chunks, qc, total_samples, dense_fast_path_on);
    let context = ctx_with_dense(
        qc,
        None,
        total_samples,
        r2_threshold,
        window_kb,
        window_variants,
        dense_fast_path_on,
    );
    if use_parallel {
        PruneOutput::from(two_phase::scan_prepared(&context, &mut source, batch_size))
    } else {
        PruneOutput::from(greedy_lazy::scan_prepared(&context, &mut source))
    }
}

/// Build a dense-only sweep: every variant has enough carriers to cross
/// [`crate::packed_dense::DENSE_PACK_THRESHOLD`] when `dense_fast_path_on
/// = true`. Pair structure is rich enough to exercise multi-event
/// pruning (clustered correlated triples spaced inside the window).
fn dense_sweep_chunks(_total_samples: u32) -> Vec<Vec<ETXRoaringGenotype>> {
    use crate::packed_dense::DENSE_PACK_THRESHOLD;
    let base: u32 = (DENSE_PACK_THRESHOLD + 200) as u32;
    let mut variants: Vec<ETXRoaringGenotype> = Vec::new();
    for group in 0..3 {
        let start = group * 50;
        for offset in 0..3 {
            let pos = group * 10_000 + offset * 100;
            let id = format!("chr1:{pos}:A:T");
            // Three correlated dense variants per group with slightly
            // different carrier ends so MAFs differ → tie-break is non
            // degenerate.
            let count = base - offset * 2;
            let alts: Vec<u32> = (start..(start + count)).collect();
            variants.push(variant(&id, &[], &alts, &[]));
        }
    }
    vec![variants]
}

/// Same shape as [`dense_sweep_chunks`] but every variant also carries
/// a deterministic, disjoint chunk of missing samples up at the high
/// end of the sample axis. Each variant gets `miss_window` missing
/// samples, so any pair has combined missing `2 * miss_window` well
/// above [`crate::packed_dense::MISS_FUSED_THRESHOLD`] — these pairs
/// take the fused 9-term has-missing kernel.
///
/// Missing slots are chosen disjoint from the het/alt ranges (which
/// occupy the bottom of the sample axis) and the per-variant missing
/// chunks overlap across variants so `m12 > 0` in many pairs — the
/// inclusion-exclusion path is exercised, not just the "no overlap"
/// degenerate case.
fn dense_sweep_chunks_with_missing(total_samples: u32) -> Vec<Vec<ETXRoaringGenotype>> {
    // Combined per-pair missing (2 * 320 = 640) clears MISS_FUSED_THRESHOLD.
    dense_sweep_chunks_with_missing_window(total_samples, 320)
}

/// [`dense_sweep_chunks_with_missing`] with `miss_window` missing samples
/// per variant.
fn dense_sweep_chunks_with_missing_window(
    total_samples: u32,
    miss_window: u32,
) -> Vec<Vec<ETXRoaringGenotype>> {
    use crate::packed_dense::DENSE_PACK_THRESHOLD;
    let base: u32 = (DENSE_PACK_THRESHOLD + 200) as u32;
    // Place the missings block above the carriers and below
    // `total_samples`, with a slide per variant so adjacent variants'
    // missings overlap. total_samples in the test is
    // `DENSE_PACK_THRESHOLD * 2 + 1024`, so the block fits past every
    // carrier range.
    let mut variants: Vec<ETXRoaringGenotype> = Vec::new();
    let mut variant_idx: u32 = 0;
    for group in 0..3 {
        let start = group * 50;
        for offset in 0..3 {
            let pos = group * 10_000 + offset * 100;
            let id = format!("chr1:{pos}:A:T");
            let count = base - offset * 2;
            let alts: Vec<u32> = (start..(start + count)).collect();
            // Missing chunk: slides by `miss_window / 2` per variant,
            // so neighbours overlap on half the chunk.
            let miss_start = base + 300 + variant_idx * (miss_window / 2);
            let miss_end = (miss_start + miss_window).min(total_samples);
            let missings: Vec<u32> = (miss_start..miss_end).collect();
            variants.push(variant(&id, &[], &alts, &missings));
            variant_idx += 1;
        }
    }
    vec![variants]
}

/// Bit-equality sweep with the dense fast path:
/// (a) parallel == greedy with the path ON, and
/// (b) ON output == OFF output (so the packed kernel never moves a
/// single decision).
#[test]
fn parallel_matches_greedy_with_dense_fast_path() {
    // Enough samples that DENSE_PACK_THRESHOLD-sized carrier sets are
    // possible without saturating the sample axis (so packed and unpacked
    // both have non-degenerate r²).
    use crate::packed_dense::DENSE_PACK_THRESHOLD;
    let total_samples: u32 = (DENSE_PACK_THRESHOLD * 2) as u32;
    let qc = SampleSetVariantQcConfig::default();
    let batch_sizes = [2usize, 7, 1024];
    let r2_levels = [0.2f64, 0.5];
    let windows = [
        (1_000_000u32, 1024usize), // wide window — most pairs in scope
        (1_000_000, 4),            // count-binding — narrow window
    ];

    let chunks = dense_sweep_chunks(total_samples);
    for &r2 in &r2_levels {
        for (window_kb, window_variants) in windows {
            let greedy_off = run_engine_with_dense(
                chunks.clone(),
                &qc,
                total_samples,
                r2,
                window_kb,
                window_variants,
                false,
                1024,
                false,
            );
            let greedy_on = run_engine_with_dense(
                chunks.clone(),
                &qc,
                total_samples,
                r2,
                window_kb,
                window_variants,
                false,
                1024,
                true,
            );
            assert_eq!(
                greedy_off, greedy_on,
                "greedy on/off mismatch r2={r2} kb={window_kb} wv={window_variants}",
            );
            for &batch_size in &batch_sizes {
                let parallel_on = run_engine_with_dense(
                    chunks.clone(),
                    &qc,
                    total_samples,
                    r2,
                    window_kb,
                    window_variants,
                    true,
                    batch_size,
                    true,
                );
                let parallel_off = run_engine_with_dense(
                    chunks.clone(),
                    &qc,
                    total_samples,
                    r2,
                    window_kb,
                    window_variants,
                    true,
                    batch_size,
                    false,
                );
                assert_eq!(
                    parallel_off, parallel_on,
                    "parallel on/off mismatch r2={r2} kb={window_kb} wv={window_variants} batch={batch_size}",
                );
                assert_eq!(
                    greedy_on, parallel_on,
                    "engine on mismatch r2={r2} kb={window_kb} wv={window_variants} batch={batch_size}",
                );
            }
        }
    }
}

/// Same on/off and greedy/parallel equality sweep as
/// [`parallel_matches_greedy_with_dense_fast_path`], but every dense
/// variant carries missing genotypes. With the relaxed `should_pack`
/// these variants are packed and the per-pair kernel takes the
/// hybrid (has-missing) path. dense-on output must equal dense-off
/// output, and greedy must equal parallel — exactly the guard the
/// missing-free path already provides, extended to has-missing.
#[test]
fn parallel_matches_greedy_with_dense_fast_path_missing() {
    use crate::packed_dense::DENSE_PACK_THRESHOLD;
    let total_samples: u32 = (DENSE_PACK_THRESHOLD * 2) as u32 + 1024;
    assert_dense_on_off_and_engines_agree(
        dense_sweep_chunks_with_missing(total_samples),
        total_samples,
    );
}

/// Same sweep with 20 missing samples per variant (combined 40, far below
/// MISS_FUSED_THRESHOLD): dense x dense pairs take the fused kernel at any
/// missing count, and output must not move.
#[test]
fn parallel_matches_greedy_with_dense_fast_path_low_missing() {
    use crate::packed_dense::DENSE_PACK_THRESHOLD;
    let total_samples: u32 = (DENSE_PACK_THRESHOLD * 2) as u32 + 1024;
    assert_dense_on_off_and_engines_agree(
        dense_sweep_chunks_with_missing_window(total_samples, 20),
        total_samples,
    );
}

fn assert_dense_on_off_and_engines_agree(chunks: Vec<Vec<ETXRoaringGenotype>>, total_samples: u32) {
    let qc = SampleSetVariantQcConfig::default();
    let batch_sizes = [2usize, 7, 1024];
    let r2_levels = [0.2f64, 0.5];
    let windows = [
        (1_000_000u32, 1024usize), // wide window — most pairs in scope
        (1_000_000, 4),            // count-binding — narrow window
    ];

    // Sanity: every variant in the sweep carries missings, so the
    // hybrid path is the relevant one. (Failures here mean the fixture
    // builder regressed.)
    for chunk in &chunks {
        for g in chunk {
            assert!(
                g.missings.cardinality() > 0,
                "dense_sweep_chunks_with_missing produced a variant with no missings"
            );
        }
    }

    for &r2 in &r2_levels {
        for (window_kb, window_variants) in windows {
            let greedy_off = run_engine_with_dense(
                chunks.clone(),
                &qc,
                total_samples,
                r2,
                window_kb,
                window_variants,
                false,
                1024,
                false,
            );
            let greedy_on = run_engine_with_dense(
                chunks.clone(),
                &qc,
                total_samples,
                r2,
                window_kb,
                window_variants,
                false,
                1024,
                true,
            );
            assert_eq!(
                greedy_off, greedy_on,
                "greedy on/off mismatch (missing) r2={r2} kb={window_kb} wv={window_variants}",
            );
            for &batch_size in &batch_sizes {
                let parallel_on = run_engine_with_dense(
                    chunks.clone(),
                    &qc,
                    total_samples,
                    r2,
                    window_kb,
                    window_variants,
                    true,
                    batch_size,
                    true,
                );
                let parallel_off = run_engine_with_dense(
                    chunks.clone(),
                    &qc,
                    total_samples,
                    r2,
                    window_kb,
                    window_variants,
                    true,
                    batch_size,
                    false,
                );
                assert_eq!(
                    parallel_off, parallel_on,
                    "parallel on/off mismatch (missing) r2={r2} kb={window_kb} wv={window_variants} batch={batch_size}",
                );
                assert_eq!(
                    greedy_on, parallel_on,
                    "engine on mismatch (missing) r2={r2} kb={window_kb} wv={window_variants} batch={batch_size}",
                );
            }
        }
    }
}

/// Exercise the `should_pack` boundary: synthesize two variants that
/// straddle the dense-pack threshold by one carrier and confirm the
/// kept-set is invariant to the on/off flag.
#[test]
fn dense_threshold_boundary_variant() {
    use crate::packed_dense::DENSE_PACK_THRESHOLD;
    let total_samples: u32 = (DENSE_PACK_THRESHOLD + 2_000) as u32;
    let just_below: Vec<u32> = (0..(DENSE_PACK_THRESHOLD as u32 - 1)).collect();
    let just_at: Vec<u32> = (0..(DENSE_PACK_THRESHOLD as u32)).collect();
    let just_above: Vec<u32> = (0..(DENSE_PACK_THRESHOLD as u32 + 1)).collect();
    let v1 = variant("chr1:1000:A:T", &[], &just_below, &[]);
    let v2 = variant("chr1:1100:A:T", &[], &just_at, &[]);
    let v3 = variant("chr1:1200:A:T", &[], &just_above, &[]);
    let qc = SampleSetVariantQcConfig::default();
    let chunks = vec![vec![v1, v2, v3]];

    for use_parallel in [false, true] {
        let off = run_engine_with_dense(
            chunks.clone(),
            &qc,
            total_samples,
            0.1,
            1_000_000,
            1024,
            use_parallel,
            1024,
            false,
        );
        let on = run_engine_with_dense(
            chunks.clone(),
            &qc,
            total_samples,
            0.1,
            1_000_000,
            1024,
            use_parallel,
            1024,
            true,
        );
        assert_eq!(
            off, on,
            "threshold-boundary mismatch use_parallel={use_parallel}"
        );
    }
}

#[test]
fn parallel_matches_greedy_with_qc_filter() {
    let qc = SampleSetVariantQcConfig {
        min_mac: Some(10),
        ..Default::default()
    };
    let supports: Vec<Vec<u32>> = vec![
        (0..30).collect(), // pass
        (0..3).collect(),  // fail (MAC=6)
        (0..15).collect(), // pass
        (0..2).collect(),  // fail (MAC=4)
        (0..25).collect(), // pass
    ];
    let variants: Vec<_> = (0..supports.len())
        .map(|i| {
            variant(
                &format!("chr1:{}:A:T", 1000 + i * 50),
                &[],
                &supports[i],
                &[],
            )
        })
        .collect();
    let greedy = run_greedy(vec![variants.clone()], &qc, 100, 0.2, 1_000_000, 1024);
    for batch_size in [2usize, 7, 1024] {
        let parallel = run_parallel(
            vec![variants.clone()],
            &qc,
            100,
            0.2,
            1_000_000,
            1024,
            batch_size,
        );
        assert_eq!(greedy, parallel, "batch={batch_size}");
    }
}

#[test]
fn cluster_pairs_match_across_strategies() {
    let v_low = variant("chr1:1000:A:T", &[], &(0..10).collect::<Vec<_>>(), &[]);
    let v_med = variant("chr1:1100:A:T", &[], &(0..20).collect::<Vec<_>>(), &[]);
    let v_high = variant("chr1:1200:A:T", &[], &(0..30).collect::<Vec<_>>(), &[]);
    let qc = SampleSetVariantQcConfig::default();
    let greedy = run_greedy(
        vec![vec![v_low.clone(), v_med.clone(), v_high.clone()]],
        &qc,
        100,
        0.1,
        1_000_000,
        1024,
    );
    for batch_size in [2usize, 7, 1024] {
        let parallel = run_parallel(
            vec![vec![v_low.clone(), v_med.clone(), v_high.clone()]],
            &qc,
            100,
            0.1,
            1_000_000,
            1024,
            batch_size,
        );
        assert_eq!(greedy, parallel, "batch={batch_size}");
    }
}

#[allow(dead_code)]
fn _force_use_of_cluster_record(_c: &ClusterRecord) {}

// ---------- equivalence A: priority-MIS reference vs sweep::resolve_graph ----------
//
// Validates Path B's load-bearing claim: greedy window-sweep ==
// priority MIS on the windowed `r2>T` conflict graph with priority
// `(MAF, earlier seq)`. Tests work on the `ConflictGraph` directly
// (no genotypes / r2 kernel) so they isolate the algorithmic claim.
//
// Two layers:
// 1. Hand-built adversarial graphs (triangle, cascade, tie, long
//    monotone-MAF chain).
// 2. Randomized window-consistent fuzz over (N, window_variants,
//    window_bp, density, seed). "Window-consistent" = every edge
//    respects both window bounds, so `resolve_graph`'s internal
//    window check never silently drops an edge our reference would
//    consider — any divergence is the algorithm's, not a definitional
//    mismatch.
mod equiv_mis_vs_resolve {
    use std::sync::Arc;

    use super::super::mis_reference::priority_mis;
    use super::super::model::{ConflictEdge, ConflictGraph, VariantMeta};
    use super::super::sweep::{resolve_graph as resolve, ScanInputs};

    fn meta(id: &str, pos: u64, maf: f64) -> VariantMeta {
        VariantMeta {
            variant_id: id.to_string(),
            chrom: Arc::from("chr1"),
            position: pos,
            maf,
        }
    }

    /// Build a ConflictGraph from `(anchor, partner, r2)` triples and
    /// run both resolvers. Edges may be supplied in any order; we sort
    /// per anchor before pushing to honour `ConflictGraph`'s
    /// ascending-partner_seq invariant.
    fn both(
        meta_vec: Vec<VariantMeta>,
        edges: Vec<(usize, usize, f64)>,
        window_variants: usize,
        window_bp: u64,
    ) -> (Vec<bool>, Vec<bool>) {
        let n = meta_vec.len();
        let mut buckets: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for (a, b, r2) in edges {
            assert!(a < b, "edges must be forward (a < b)");
            buckets[a].push((b, r2));
        }
        for bucket in buckets.iter_mut() {
            bucket.sort_by_key(|(p, _)| *p);
        }
        let mut graph = ConflictGraph::with_capacity(n);
        for (anchor, bucket) in buckets.into_iter().enumerate() {
            for (partner, r2) in bucket {
                graph.push_edge(
                    anchor,
                    ConflictEdge {
                        partner_seq: partner,
                        r2,
                    },
                );
            }
        }
        let resolve_alive = resolve(&ScanInputs {
            chrom: "chr1",
            graph: &graph,
            variant_meta: &meta_vec,
            window_variants,
            window_bp,
            trace: None,
        })
        .alive;
        let mis_alive = priority_mis(&graph, &meta_vec);
        (mis_alive, resolve_alive)
    }

    fn assert_match(label: &str, mis: &[bool], resolve_alive: &[bool]) {
        if mis != resolve_alive {
            let diffs: Vec<usize> = (0..mis.len())
                .filter(|&i| mis[i] != resolve_alive[i])
                .collect();
            panic!(
                "{label}: MIS != resolve at seqs {:?}\n  mis alive:     {:?}\n  resolve alive: {:?}",
                diffs, mis, resolve_alive
            );
        }
    }

    // ---------- hand-built adversarial graphs ----------

    #[test]
    fn triangle_three_pairwise_correlated_keeps_top_maf() {
        // Same fixture as sweep::tests::triangle_keeps_highest_maf.
        let m = vec![meta("A", 0, 0.30), meta("B", 10, 0.50), meta("C", 20, 0.40)];
        let (mis, res) = both(
            m,
            vec![(0, 1, 0.30), (0, 2, 0.30), (1, 2, 0.30)],
            1024,
            1_000_000,
        );
        // Only B (highest MAF) survives.
        assert_eq!(res, vec![false, true, false]);
        assert_match("triangle", &mis, &res);
    }

    #[test]
    fn cascade_b_dies_to_w_a_and_c_alive() {
        // Mirrors sweep::tests::cascade_b_dies_via_immediate_forward_neighbour.
        let m = vec![
            meta("W", 0, 0.46),
            meta("B", 10, 0.42),
            meta("A", 20, 0.45),
            meta("C", 30, 0.29),
        ];
        let (mis, res) = both(
            m,
            vec![(0, 1, 0.38), (1, 2, 0.58), (1, 3, 0.27)],
            1024,
            1_000_000,
        );
        // Expected: W, A, C alive; B dead.
        assert_eq!(res, vec![true, false, true, true]);
        assert_match("cascade", &mis, &res);
    }

    #[test]
    fn maf_tie_keeps_earlier_seq() {
        // Two correlated variants with equal MAF: earlier wins
        // (decide_pair's `(1-eps)*` rule).
        let m = vec![meta("A", 0, 0.30), meta("B", 10, 0.30)];
        let (mis, res) = both(m, vec![(0, 1, 0.30)], 1024, 1_000_000);
        assert_eq!(res, vec![true, false]);
        assert_match("maf_tie", &mis, &res);
    }

    #[test]
    fn long_monotone_chain_disproves_equivalence() {
        // STRUCTURAL DISPROOF of "PLINK == priority MIS" — the smallest
        // counterexample.
        //
        // 12 variants with MAFs that climb 0.10..0.60 then descend
        // 0.55..0.05; adjacent pairs correlated (linear chain), window
        // covers the whole chain.
        //
        // PLINK's left-to-right sweep:
        //   V0 hits V1 (higher MAF) -> V0 dies.
        //   V1 hits V2 -> V1 dies.  (V1's "would-be-rescuer" V0 is dead,
        //                            its forward neighbor V2 has higher
        //                            MAF, so V1 has no escape.)
        //   V2 -> V3 -> V4 -> V5: each dies to its right neighbor.
        //   V5 wins, kills V6. V7 kills V8. V9 kills V10. V11 alone.
        //   -> { V5, V7, V9, V11 } alive (4 kept).
        //
        // Priority MIS (process by MAF desc, ties by smaller seq):
        //   V5 (0.60) kept -> removes V4, V6.
        //   V6, V4 already removed, skip.
        //   V7 (0.45) kept -> removes V8.
        //   V3 (0.40) kept (V4 already dead; V2 lower priority) ->
        //                 removes V2.
        //   V9 (0.25) kept -> removes V10.
        //   V1 (0.20) kept (V0 lower priority; V2 already dead) ->
        //                 removes V0.
        //   V11 (0.05) kept (V10 already dead).
        //   -> { V1, V3, V5, V7, V9, V11 } alive (6 kept).
        //
        // Both are valid maximal independent sets on the conflict graph
        // (no two correlated kept variants), but PLINK's order-sensitive
        // sweep finds a SMALLER MIS than priority MIS. This rules out
        // Path B as a byte-identical replacement: parallel priority-MIS
        // rounds would diverge from PLINK on every cascade like this.
        let mafs: Vec<f64> = vec![
            0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.55, 0.45, 0.35, 0.25, 0.15, 0.05,
        ];
        let m: Vec<VariantMeta> = mafs
            .iter()
            .enumerate()
            .map(|(i, &maf)| meta(&format!("V{i}"), i as u64 * 10, maf))
            .collect();
        let edges: Vec<(usize, usize, f64)> =
            (0..mafs.len() - 1).map(|i| (i, i + 1, 0.5)).collect();
        let (mis, res) = both(m, edges, 1024, 1_000_000);
        assert_eq!(
            res,
            vec![false, false, false, false, false, true, false, true, false, true, false, true,],
            "PLINK keeps 4 (V5, V7, V9, V11)"
        );
        assert_eq!(
            mis,
            vec![false, true, false, true, false, true, false, true, false, true, false, true,],
            "priority MIS keeps 6 (adds V1, V3) — algorithmic non-equivalence"
        );
        assert_ne!(mis, res, "the disproof: equivalence A FAILS here");
    }

    #[test]
    fn isolated_nodes_all_kept() {
        // No edges -> every variant survives in both.
        let m = vec![meta("A", 0, 0.10), meta("B", 10, 0.20), meta("C", 20, 0.30)];
        let (mis, res) = both(m, vec![], 1024, 1_000_000);
        assert_eq!(res, vec![true; 3]);
        assert_match("isolated", &mis, &res);
    }

    #[test]
    fn kb_window_excludes_edge_resolve_keeps_both_mis_should_too() {
        // The graph contains an edge (0, 1) but the kb window cuts pos
        // 1_000_001 out of pos 0's reach. resolve's internal window
        // check filters the edge -> both alive. Our reference uses ONLY
        // graph edges -> it would treat (0,1) as a conflict and kill
        // one. This is the "window-inconsistent graph" case the docs
        // warn about; we EXPECT a divergence and assert it is bounded
        // to that synthetic mismatch (NOT a bug in MIS — a reminder
        // that fuzz must be window-consistent).
        let m = vec![meta("A", 0, 0.50), meta("B", 1_000_001, 0.30)];
        let (mis, res) = both(m, vec![(0, 1, 0.30)], 1024, 1_000_000);
        // resolve: both alive (edge dropped by window check)
        assert_eq!(res, vec![true, true]);
        // mis: A wins (higher MAF), B dies (only neighbor is A).
        assert_eq!(mis, vec![true, false]);
        // This intentional mismatch documents the invariant: feed MIS
        // window-consistent graphs only. The fuzz harness below enforces
        // window-consistency by construction.
    }

    // ---------- randomized window-consistent fuzz ----------

    /// Tiny LCG (no extra dep beyond what's already in the crate).
    /// Deterministic per seed; quality is fine for fuzz parameter
    /// generation (not crypto).
    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Self {
            // Avoid the all-zero state.
            Self(seed.wrapping_add(0x9E3779B97F4A7C15))
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn next_f64(&mut self) -> f64 {
            // 53-bit fraction in [0,1).
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn next_below(&mut self, ceiling: usize) -> usize {
            (self.next_u64() as usize) % ceiling.max(1)
        }
    }

    /// Build a window-consistent random graph and run both resolvers.
    fn fuzz_one(
        n: usize,
        window_variants: usize,
        window_bp: u64,
        density: f64,
        seed: u64,
    ) -> (Vec<bool>, Vec<bool>, Vec<VariantMeta>, usize) {
        let mut rng = Lcg::new(seed);
        // Variants at random positions, monotone. Mix of dense/sparse
        // spacing to exercise both count- and kb-binding regimes.
        let mut positions: Vec<u64> = Vec::with_capacity(n);
        let mut p: u64 = 0;
        for _ in 0..n {
            p += 1 + (rng.next_below(20) as u64); // step 1..=20
            positions.push(p);
        }
        let mafs: Vec<f64> = (0..n)
            .map(|_| 0.01 + 0.49 * rng.next_f64()) // MAF in [0.01, 0.5)
            .collect();
        let meta_vec: Vec<VariantMeta> = (0..n)
            .map(|i| meta(&format!("V{i}"), positions[i], mafs[i]))
            .collect();

        // Window-consistent edges only: (i,j) with j-i<=W and pos[j]-pos[i]<=window_bp.
        // Insert in ascending (anchor, partner) order so push_edge invariants hold
        // without an extra sort.
        let mut graph = ConflictGraph::with_capacity(n);
        let mut edge_count = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                if j - i > window_variants {
                    break;
                }
                if positions[j] - positions[i] > window_bp {
                    break;
                }
                if rng.next_f64() < density {
                    let r2 = 0.1 + 0.89 * rng.next_f64(); // above any reasonable T
                    graph.push_edge(i, ConflictEdge { partner_seq: j, r2 });
                    edge_count += 1;
                }
            }
        }

        let resolve_alive = resolve(&ScanInputs {
            chrom: "chr1",
            graph: &graph,
            variant_meta: &meta_vec,
            window_variants,
            window_bp,
            trace: None,
        })
        .alive;
        let mis_alive = priority_mis(&graph, &meta_vec);
        (mis_alive, resolve_alive, meta_vec, edge_count)
    }

    /// Outcome of a single fuzz instance: did MIS match PLINK's resolve?
    /// On mismatch, also surface the per-seq kept count delta (MIS is
    /// always >= PLINK for "kept" count when it diverges, because it is
    /// a TRUE maximal independent set; PLINK's order-sensitive sweep can
    /// settle on a smaller MIS in cascade topologies).
    #[derive(Default)]
    struct FuzzStats {
        instances: u64,
        mismatches: u64,
        total_edges: u64,
        // Worst-case |mis_kept| - |resolve_kept| (always >= 0 in practice).
        max_extra_kept_in_mis: i64,
    }

    fn run_fuzz(
        name: &str,
        configs: &[(usize, usize, u64, f64)], // (n, window_variants, window_bp, density)
        seeds: u64,
    ) -> FuzzStats {
        let mut stats = FuzzStats::default();
        for &(n, w, wbp, density) in configs {
            for seed in 0..seeds {
                let (mis, res, _meta, edges) = fuzz_one(n, w, wbp, density, seed);
                stats.instances += 1;
                stats.total_edges += edges as u64;
                if mis != res {
                    stats.mismatches += 1;
                    let mis_kept = mis.iter().filter(|&&b| b).count() as i64;
                    let res_kept = res.iter().filter(|&&b| b).count() as i64;
                    let delta = mis_kept - res_kept;
                    if delta > stats.max_extra_kept_in_mis {
                        stats.max_extra_kept_in_mis = delta;
                    }
                }
            }
        }
        eprintln!(
            "{name}: {} instances, {} edges total, {} mismatches ({:.1}%), max |mis|-|resolve|={}",
            stats.instances,
            stats.total_edges,
            stats.mismatches,
            100.0 * stats.mismatches as f64 / stats.instances.max(1) as f64,
            stats.max_extra_kept_in_mis,
        );
        stats
    }

    // The three fuzz tests below ASSERT that mismatches exist — they
    // exist to PROVE the structural non-equivalence by exhausting many
    // random instances, not to claim equivalence. If a future change to
    // either algorithm accidentally made them equal, these would fail
    // and surface that surprise.

    #[test]
    fn fuzz_count_binding_window_demonstrates_non_equivalence() {
        // Tight count window across various densities. Cascade topologies
        // are common at higher density -> many mismatches.
        let stats = run_fuzz(
            "fuzz_count_binding",
            &[
                (50, 8, 1_000_000_000, 0.30),
                (100, 16, 1_000_000_000, 0.20),
                (200, 32, 1_000_000_000, 0.15),
                (300, 64, 1_000_000_000, 0.10),
            ],
            40,
        );
        assert!(
            stats.mismatches > 0,
            "expected MIS != resolve mismatches in cascade-prone count windows"
        );
        // MIS produces a true MIS -> kept count >= resolve's in mismatches.
        assert!(stats.max_extra_kept_in_mis >= 1);
    }

    #[test]
    fn fuzz_kb_binding_window_demonstrates_non_equivalence() {
        // Same disproof in the kb-binding regime (window_variants huge,
        // window_bp tight).
        let stats = run_fuzz(
            "fuzz_kb_binding",
            &[
                (50, 100_000_000, 30, 0.30),
                (100, 100_000_000, 50, 0.20),
                (200, 100_000_000, 80, 0.15),
                (300, 100_000_000, 120, 0.10),
            ],
            40,
        );
        assert!(
            stats.mismatches > 0,
            "expected MIS != resolve mismatches in kb-binding regime"
        );
    }

    #[test]
    fn fuzz_dense_graph_small_n_demonstrates_non_equivalence() {
        // Small dense graphs -> tight cliques + cascades.
        let stats = run_fuzz(
            "fuzz_dense_small_n",
            &[
                (10, 10, 1_000_000_000, 0.5),
                (15, 15, 1_000_000_000, 0.7),
                (20, 20, 1_000_000_000, 0.9),
                (30, 30, 1_000_000_000, 0.5),
            ],
            50,
        );
        assert!(stats.mismatches > 0);
    }
}

// ---------- approx-mis engine: oracle = priority_mis, NOT greedy/parallel ----------
//
// The MIS engine is deliberately NOT byte-identical to greedy/parallel
// (proved structurally by `equiv_mis_vs_resolve::long_monotone_chain_*`).
// Its correctness oracle is `mis_reference::priority_mis` over the same
// windowed `r2 > T` conflict graph. These tests build that reference graph
// from the identical genotypes/window and assert set equality, plus
// determinism (thread-count invariance), dense on/off invariance, and that
// it genuinely diverges from greedy somewhere.
mod approx_mis_engine {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use rayon::ThreadPoolBuilder;

    use crate::parquet_ld::extract_position;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::roaring_bit_counts::calculate_ld_metrics;
    use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;

    use super::super::approx_mis;
    use super::super::kernel::{evaluate_variant_qc_reindexed, QcDecision};
    use super::super::mis_reference::priority_mis;
    use super::super::model::{ConflictEdge, ConflictGraph, VariantMeta};
    use super::super::pair_rule::above_threshold;
    use super::{ctx, ctx_with_dense, InMemorySource, PruneOutput};

    fn run_approx_mis(
        chunks: Vec<Vec<ETXRoaringGenotype>>,
        qc: &SampleSetVariantQcConfig,
        total_samples: u32,
        r2_threshold: f64,
        window_kb: u32,
        window_variants: usize,
    ) -> PruneOutput {
        let mut source = InMemorySource::build(chunks, qc, total_samples);
        let context = ctx(
            qc,
            None,
            total_samples,
            r2_threshold,
            window_kb,
            window_variants,
        );
        PruneOutput::from(approx_mis::scan_prepared(&context, &mut source))
    }

    fn run_approx_mis_with_dense(
        chunks: Vec<Vec<ETXRoaringGenotype>>,
        qc: &SampleSetVariantQcConfig,
        total_samples: u32,
        r2_threshold: f64,
        window_kb: u32,
        window_variants: usize,
        dense_fast_path_on: bool,
    ) -> PruneOutput {
        let mut source =
            InMemorySource::build_with_dense(chunks, qc, total_samples, dense_fast_path_on);
        let context = ctx_with_dense(
            qc,
            None,
            total_samples,
            r2_threshold,
            window_kb,
            window_variants,
            dense_fast_path_on,
        );
        PruneOutput::from(approx_mis::scan_prepared(&context, &mut source))
    }

    /// Replicate the source's QC + position-sort + monotonic-seq pass to
    /// recover the prepared variant list (id, pos, maf, genotype).
    fn prepared_list(
        chunks: Vec<Vec<ETXRoaringGenotype>>,
        qc: &SampleSetVariantQcConfig,
        total_samples: u32,
    ) -> Vec<(String, u64, f64, ETXRoaringGenotype)> {
        let mut out: Vec<(String, u64, f64, ETXRoaringGenotype)> = Vec::new();
        for chunk in chunks {
            let mut block: Vec<(u64, ETXRoaringGenotype)> = chunk
                .into_iter()
                .map(|g| (extract_position(&g.variant_id).unwrap_or(0), g))
                .collect();
            block.sort_by_key(|(p, _)| *p);
            for (pos, g) in block {
                if let QcDecision::Pass { maf, .. } =
                    evaluate_variant_qc_reindexed(qc, &g, total_samples)
                {
                    out.push((g.variant_id.clone(), pos, maf, g));
                }
            }
        }
        out
    }

    /// Build the full windowed conflict graph from the same genotypes the
    /// engine sees, run the sequential `priority_mis` oracle, and return
    /// (kept, pruned) id sets.
    fn reference_mis_sets(
        chunks: Vec<Vec<ETXRoaringGenotype>>,
        qc: &SampleSetVariantQcConfig,
        total_samples: u32,
        r2_threshold: f64,
        window_kb: u32,
        window_variants: usize,
    ) -> (BTreeSet<String>, BTreeSet<String>) {
        let prepared = prepared_list(chunks, qc, total_samples);
        let n = prepared.len();
        let window_bp = window_kb as u64 * 1000;
        let chrom: Arc<str> = Arc::from("chr1");
        let meta: Vec<VariantMeta> = prepared
            .iter()
            .map(|(id, pos, maf, _)| VariantMeta {
                variant_id: id.clone(),
                chrom: Arc::clone(&chrom),
                position: *pos,
                maf: *maf,
            })
            .collect();
        let mut graph = ConflictGraph::with_capacity(n);
        for i in 0..n {
            for j in (i + 1)..n {
                if j - i > window_variants {
                    break;
                }
                if prepared[j].1 - prepared[i].1 > window_bp {
                    break;
                }
                let (r2, _d) = calculate_ld_metrics(&prepared[i].3, &prepared[j].3, total_samples);
                if above_threshold(r2, r2_threshold) {
                    graph.push_edge(i, ConflictEdge { partner_seq: j, r2 });
                }
            }
        }
        let alive = priority_mis(&graph, &meta);
        let mut kept = BTreeSet::new();
        let mut pruned = BTreeSet::new();
        for (idx, &a) in alive.iter().enumerate() {
            if a {
                kept.insert(meta[idx].variant_id.clone());
            } else {
                pruned.insert(meta[idx].variant_id.clone());
            }
        }
        (kept, pruned)
    }

    fn engine_sets(out: &PruneOutput) -> (BTreeSet<String>, BTreeSet<String>) {
        (
            out.kept_ids.iter().cloned().collect(),
            out.pruned_ids.iter().cloned().collect(),
        )
    }

    /// The load-bearing correctness test: the engine's kept/pruned sets
    /// equal the `priority_mis` oracle over the same conflict graph across
    /// fixtures / r2 / window regimes. Uses dense OFF so both sides route
    /// r2 through the canonical croaring kernel.
    #[test]
    fn approx_mis_matches_priority_mis_across_sweeps() {
        let total = 100u32;
        let qc = SampleSetVariantQcConfig::default();
        let r2_levels = [0.2f64, 0.5, 0.9];
        let windows = [
            (1_000u32, 1024usize), // kb-binding
            (1_000_000, 2),        // count-binding
            (1_000_000, 1024),     // neither binds
        ];
        for (label, chunks) in super::sweep_chunks() {
            for &r2 in &r2_levels {
                for (window_kb, window_variants) in windows {
                    let out =
                        run_approx_mis(chunks.clone(), &qc, total, r2, window_kb, window_variants);
                    let (ek, ep) = engine_sets(&out);
                    let (rk, rp) = reference_mis_sets(
                        chunks.clone(),
                        &qc,
                        total,
                        r2,
                        window_kb,
                        window_variants,
                    );
                    assert_eq!(
                        ek, rk,
                        "kept mismatch vs priority_mis label={label} r2={r2} kb={window_kb} wv={window_variants}"
                    );
                    assert_eq!(
                        ep, rp,
                        "pruned mismatch vs priority_mis label={label} r2={r2} kb={window_kb} wv={window_variants}"
                    );
                }
            }
        }
    }

    /// Output is independent of rayon thread count (1 vs 2 vs 6): the
    /// frozen-snapshot read + serial seq-ordered apply make the result
    /// deterministic regardless of scheduling.
    #[test]
    fn approx_mis_is_deterministic_across_thread_counts() {
        use crate::packed_dense::DENSE_PACK_THRESHOLD;
        let total: u32 = (DENSE_PACK_THRESHOLD * 2) as u32 + 1024;
        let qc = SampleSetVariantQcConfig::default();
        let chunks = super::dense_sweep_chunks_with_missing(total);

        let run = |threads: usize| -> PruneOutput {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    run_approx_mis_with_dense(
                        chunks.clone(),
                        &qc,
                        total,
                        0.2,
                        1_000_000,
                        1024,
                        true,
                    )
                })
        };
        let base = run(1);
        for threads in [2usize, 6] {
            assert_eq!(
                base,
                run(threads),
                "approx-mis output changed at threads={threads}"
            );
        }
    }

    /// The packed-plane kernel never moves a single MIS decision: dense
    /// ON output equals dense OFF output, on both the missing-free and the
    /// has-missing dense sweeps.
    #[test]
    fn approx_mis_dense_on_equals_off() {
        use crate::packed_dense::DENSE_PACK_THRESHOLD;
        let qc = SampleSetVariantQcConfig::default();
        let r2_levels = [0.2f64, 0.5];
        let windows = [(1_000_000u32, 1024usize), (1_000_000, 4)];

        let total_nm: u32 = (DENSE_PACK_THRESHOLD * 2) as u32;
        let total_m: u32 = (DENSE_PACK_THRESHOLD * 2) as u32 + 1024;
        let cases = [
            (super::dense_sweep_chunks(total_nm), total_nm, "no_missing"),
            (
                super::dense_sweep_chunks_with_missing(total_m),
                total_m,
                "missing",
            ),
            (
                super::dense_sweep_chunks_with_missing_window(total_m, 20),
                total_m,
                "low_missing",
            ),
        ];
        for (chunks, total, tag) in cases {
            for &r2 in &r2_levels {
                for (window_kb, window_variants) in windows {
                    let off = run_approx_mis_with_dense(
                        chunks.clone(),
                        &qc,
                        total,
                        r2,
                        window_kb,
                        window_variants,
                        false,
                    );
                    let on = run_approx_mis_with_dense(
                        chunks.clone(),
                        &qc,
                        total,
                        r2,
                        window_kb,
                        window_variants,
                        true,
                    );
                    assert_eq!(
                        off, on,
                        "approx-mis dense on/off mismatch tag={tag} r2={r2} kb={window_kb} wv={window_variants}"
                    );
                }
            }
        }
    }

    /// Every pruned variant's resolved representative is a kept variant
    /// (and not itself): the rep is the highest-priority kept conflicting
    /// neighbor that removed it.
    #[test]
    fn approx_mis_cluster_reps_are_kept() {
        let v_low = super::variant("chr1:1000:A:T", &[], &(0..10).collect::<Vec<_>>(), &[]);
        let v_med = super::variant("chr1:1100:A:T", &[], &(0..20).collect::<Vec<_>>(), &[]);
        let v_high = super::variant("chr1:1200:A:T", &[], &(0..30).collect::<Vec<_>>(), &[]);
        let qc = SampleSetVariantQcConfig::default();
        let out = run_approx_mis(
            vec![vec![v_low, v_med, v_high]],
            &qc,
            100,
            0.1,
            1_000_000,
            1024,
        );
        assert_eq!(out.kept_ids, vec!["chr1:1200:A:T".to_string()]);
        let kept: BTreeSet<&str> = out.kept_ids.iter().map(|s| s.as_str()).collect();
        assert!(
            !out.cluster_pairs.is_empty(),
            "expected cluster edges for pruned variants"
        );
        for (rep, clustered) in &out.cluster_pairs {
            assert!(
                kept.contains(rep.as_str()),
                "representative {rep} must be kept"
            );
            assert_ne!(rep, clustered, "no self-clustering");
        }
    }

    /// Lock in the intended NON-equivalence with the sweep-based greedy
    /// engine: across the sweep there must be at least one config where
    /// the MIS kept set differs from greedy (otherwise the engine has
    /// silently regressed into a PLINK clone).
    #[test]
    fn approx_mis_diverges_from_greedy_somewhere() {
        let total = 100u32;
        let qc = SampleSetVariantQcConfig::default();
        let r2_levels = [0.2f64, 0.5, 0.9];
        let windows = [(1_000u32, 1024usize), (1_000_000, 2), (1_000_000, 1024)];
        let mut found = false;
        for (_label, chunks) in super::sweep_chunks() {
            for &r2 in &r2_levels {
                for (window_kb, window_variants) in windows {
                    let greedy = super::run_greedy(
                        chunks.clone(),
                        &qc,
                        total,
                        r2,
                        window_kb,
                        window_variants,
                    );
                    let mis =
                        run_approx_mis(chunks.clone(), &qc, total, r2, window_kb, window_variants);
                    if greedy != mis {
                        found = true;
                    }
                }
            }
        }
        assert!(
            found,
            "approx-mis must differ from greedy on at least one sweep config (it is a true MIS, not PLINK)"
        );
    }
}

// ---------- r² bound skip modes ----------

/// The exact r² bound skip is output-identical in every prune mode on non-HWE
/// genotypes, including the hom-alt vs het singleton pair
/// (r² = 1) that the old haplotype MAF bound skipped at `r2 = 0.5`.
mod r2_bound_skip_on_off {
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;

    use super::super::model::ChromosomePruneResult;
    use super::super::{approx_mis, greedy_lazy, two_phase};
    use super::{ctx, variant, InMemorySource, PruneOutput, R2BoundSkip};

    const TOTAL: u32 = 100;
    const MODES: [&str; 4] = [
        "greedy",
        "parallel_batch2",
        "parallel_batch1024",
        "approx_mis",
    ];

    fn fixture() -> Vec<Vec<ETXRoaringGenotype>> {
        let range = |lo: u32, hi: u32| (lo..hi).collect::<Vec<_>>();
        vec![vec![
            variant("chr1:1000:A:T", &[], &[7], &[]),
            variant("chr1:1100:A:T", &[7], &[], &[]),
            variant("chr1:1200:A:T", &range(0, 50), &[], &[]),
            variant("chr1:1300:A:T", &range(10, 60), &range(60, 70), &[]),
            variant("chr1:1400:A:T", &range(0, 45), &range(45, 50), &[]),
            variant("chr1:1500:A:T", &[3, 4], &[5], &[]),
            variant("chr1:1600:A:T", &range(0, 50), &[], &range(90, 95)),
            variant("chr1:1700:A:T", &[80, 81], &[], &range(90, 95)),
            // Structural missingness: 1800 is missing exactly where 1900
            // carries its extra hets, so the pair has r² = 1 over the jointly
            // called samples while own-called frequencies suggest ≈ 0.17.
            variant("chr1:1800:A:T", &range(0, 10), &[], &range(10, 60)),
            variant("chr1:1900:A:T", &range(0, 60), &[], &[]),
        ]]
    }

    fn run(
        mode: &str,
        r2: f64,
        r2_bound_skip: R2BoundSkip,
        qc: &SampleSetVariantQcConfig,
    ) -> ChromosomePruneResult {
        let mut source = InMemorySource::build(fixture(), qc, TOTAL);
        let mut context = ctx(qc, None, TOTAL, r2, 1_000_000, 1024);
        context.r2_bound_skip = r2_bound_skip;
        match mode {
            "greedy" => greedy_lazy::scan_prepared(&context, &mut source),
            "parallel_batch2" => two_phase::scan_prepared(&context, &mut source, 2),
            "parallel_batch1024" => two_phase::scan_prepared(&context, &mut source, 1024),
            "approx_mis" => approx_mis::scan_prepared(&context, &mut source),
            other => unreachable!("unknown mode {other}"),
        }
    }

    #[test]
    fn every_prune_mode_is_identical_with_exact_skip_and_skip_off() {
        let qc = SampleSetVariantQcConfig::default();
        for mode in MODES {
            let mut skipped = 0;
            for r2 in [0.2f64, 0.5, 0.9] {
                let on = run(mode, r2, R2BoundSkip::Exact, &qc);
                let off = run(mode, r2, R2BoundSkip::Off, &qc);
                skipped += on.stats.r2_bound_skipped;
                assert_eq!(off.stats.r2_bound_skipped, 0, "mode={mode} r2={r2}");
                assert_eq!(
                    PruneOutput::from(on),
                    PruneOutput::from(off),
                    "mode={mode} r2={r2}"
                );
            }
            assert!(skipped > 0, "mode={mode} never exercised the skip");
        }
    }

    /// `chr1:1600`, `chr1:1700` and `chr1:1800` carry missing calls, so
    /// `exact` computes every pair they are in; `fast` also skips the ones no
    /// placement of the missing calls can lift to the threshold. The kept set
    /// matches `off`, including the structural `chr1:1800` / `chr1:1900` pair.
    #[test]
    fn fast_skip_also_drops_pairs_with_missing_calls_and_matches_off() {
        let qc = SampleSetVariantQcConfig::default();
        for mode in MODES {
            for r2 in [0.2f64, 0.5, 0.9] {
                let exact = run(mode, r2, R2BoundSkip::Exact, &qc);
                let fast = run(mode, r2, R2BoundSkip::Fast, &qc);
                let off = run(mode, r2, R2BoundSkip::Off, &qc);
                assert!(
                    fast.stats.r2_bound_skipped > exact.stats.r2_bound_skipped,
                    "mode={mode} r2={r2}: fast={} exact={}",
                    fast.stats.r2_bound_skipped,
                    exact.stats.r2_bound_skipped
                );
                let fast_out = PruneOutput::from(fast);
                let kept_both = fast_out.kept_ids.iter().any(|id| id == "chr1:1800:A:T")
                    && fast_out.kept_ids.iter().any(|id| id == "chr1:1900:A:T");
                assert!(!kept_both, "mode={mode} r2={r2}: r2 = 1 pair survived");
                assert_eq!(fast_out, PruneOutput::from(off), "mode={mode} r2={r2}");
            }
        }
    }

    #[test]
    fn hom_alt_vs_het_singleton_pair_is_pruned_with_the_skip_on() {
        let qc = SampleSetVariantQcConfig::default();
        for mode in ["greedy", "parallel_batch2", "approx_mis"] {
            let out = PruneOutput::from(run(mode, 0.5, R2BoundSkip::Exact, &qc));
            let kept_both = out.kept_ids.iter().any(|id| id == "chr1:1000:A:T")
                && out.kept_ids.iter().any(|id| id == "chr1:1100:A:T");
            assert!(!kept_both, "mode={mode}: r2 = 1 pair survived pruning");
        }
    }
}
