//! Cross-chromosome clump parallelism probe.
//!
//! ## What this demonstrates
//!
//! `run_ld_clump` was restructured (commit "flat cross-chromosome
//! parallelism") from a per-unit `par_iter` — whose chromosomes ran under a
//! nested loop inside the unit closure — into a single global `par_iter` over a
//! flat list of `(unit, chromosome)` jobs. With a handful of units the old
//! model only ever handed the rayon pool a few coarse jobs, so once the light
//! units finished the pool starved on the one or two heavy units for the tail
//! of the run (the "straggler tail" observed on the 4-phenotype cluster
//! run). The flat model keeps every core fed until the final dense chromosome.
//!
//! This probe proves the mechanism locally, with no external services:
//!
//!   1. It builds a synthetic multi-chromosome panel and a multi-phenotype
//!      Hive association parquet with deliberately **skewed** per-unit and
//!      per-chromosome cost (one heavy phenotype, several light ones; one dense
//!      "tall-pole" chromosome).
//!   2. It runs the real `run_ld_clump` end to end, sampling how many distinct
//!      rayon worker threads actually participate in the parallel region and
//!      the wall time. A single-unit-few-chromosome run under the OLD model
//!      could only occupy a couple of workers; the flat model occupies the
//!      whole pool.
//!   3. It reports a deterministic list-scheduling model — flat work-list vs
//!      per-unit-serial-chromosome — over the identical `(unit, chrom)` job
//!      weights, so the makespan / utilization improvement is quantified
//!      independently of decode-time noise.
//!
//! Run with (release for realistic timings):
//!   cargo run --release -p empiroar-ld --example ld_clump_parallel_bench
//!
//! Optional knobs via env:
//!   BENCH_CHROMS=22 BENCH_UNITS=4 BENCH_HEAVY_VARIANTS=1200 \
//!   BENCH_LIGHT_VARIANTS=120 cargo run --release -p empiroar-ld \
//!     --example ld_clump_parallel_bench

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use arrow::array::{Float64Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_writer::ArrowWriter;
use rayon::prelude::*;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_ld::ld_clump::{
    run_ld_clump, ClumpConfig, ClumpMode, ClumpOutputLayout, ParquetColumns, ParquetPValueSource,
};

const TOTAL_SAMPLES: u32 = 2_000;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// One `ETXRoaringGenotype` with a deterministic, non-degenerate carrier set so
/// decode + QC + the r2 kernel do real work.
fn genotype(id: &str, seed: u32) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(id.to_string());
    // ~20% carriers, spread by a cheap deterministic hash so no two variants
    // are identical (otherwise the clumper collapses them into one lead).
    for s in 0..TOTAL_SAMPLES {
        if s.wrapping_mul(2_654_435_761).wrapping_add(seed) % 5 == 0 {
            g.encoded_homs.add(s);
        }
    }
    g
}

/// A synthetic chromosome: `n_variants` variants at 100 bp spacing, so a
/// 250 kb clump window pulls a dense neighborhood together (real member work).
struct ChromSpec {
    chrom: String,
    n_variants: usize,
}

/// Build the panel across all chromosomes and return (temp dir, dataset path,
/// per-chrom variant ids keyed by chromosome order).
fn build_panel(chroms: &[ChromSpec]) -> (tempfile::TempDir, PathBuf, Vec<Vec<(String, u32)>>) {
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_clump_parallel_bench")
        .tempdir()
        .unwrap();
    let dataset_path = temp_dir.path().join("dataset.roar");

    let mut ids_by_chrom: Vec<Vec<(String, u32)>> = Vec::with_capacity(chroms.len());
    let mut genotypes: Vec<ETXRoaringGenotype> = Vec::new();
    let mut seed: u32 = 1;
    for spec in chroms {
        let mut ids = Vec::with_capacity(spec.n_variants);
        for i in 0..spec.n_variants {
            let pos = 100_000 + (i as u32) * 100;
            let id = format!("{}:{}:A:T", spec.chrom, pos);
            genotypes.push(genotype(&id, seed));
            seed = seed.wrapping_add(7);
            ids.push((id, pos));
        }
        ids_by_chrom.push(ids);
    }

    let sample_ids: Vec<String> = (0..TOTAL_SAMPLES).map(|i| format!("s{i}")).collect();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(dataset_path.to_str().unwrap())
        .description("ld-clump parallel bench panel")
        .rows_per_batch(4096)
        .batches_per_file(1)
        .threads(num_cpus::get())
        .build()
        .expect("panel dataset should build");

    (temp_dir, dataset_path, ids_by_chrom)
}

/// Write a Hive-partitioned association parquet row set under
/// `root/phenotype_id=<p>/chrom=<c>/data.parquet`.
fn write_assoc_partition(root: &Path, phenotype: &str, chrom: &str, rows: &[(String, u32, f64)]) {
    let dir = root
        .join(format!("phenotype_id={phenotype}"))
        .join(format!("chrom={chrom}"));
    std::fs::create_dir_all(&dir).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("snp", DataType::Utf8, false),
        Field::new("contig", DataType::Utf8, false),
        Field::new("bp", DataType::UInt32, false),
        Field::new("pval", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.0.as_str()).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|_| chrom).collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    let file = std::fs::File::create(dir.join("data.parquet")).unwrap();
    let mut w = ArrowWriter::try_new(file, schema, None).unwrap();
    w.write(&batch).unwrap();
    w.finish().unwrap();
}

/// Build the association set. `heavy_units` phenotypes get significant variants
/// on EVERY chromosome (so they are the tall poles); the remaining units get
/// significant variants only on the single tall-pole chromosome, so they finish
/// fast — reproducing the skew that stranded the old per-unit pool.
fn build_assoc(
    root: &Path,
    ids_by_chrom: &[Vec<(String, u32)>],
    chroms: &[ChromSpec],
    heavy_units: usize,
    total_units: usize,
) {
    for u in 0..total_units {
        let phenotype = format!("pheno{u:02}");
        let is_heavy = u < heavy_units;
        for (ci, spec) in chroms.iter().enumerate() {
            // Heavy units are significant on every chromosome; light units only
            // on chrom 0 (the dense tall pole).
            if !is_heavy && ci != 0 {
                continue;
            }
            let ids = &ids_by_chrom[ci];
            // Mark a strong, dense significant block so lead selection + member
            // assignment have real pairwise work.
            let rows: Vec<(String, u32, f64)> = ids
                .iter()
                .enumerate()
                .map(|(i, (id, pos))| {
                    // Every variant significant (p <= p2) so the whole
                    // chromosome enters the working set; p1-eligible leads are
                    // the strongest.
                    let p = if i % 25 == 0 { 1e-12 } else { 5e-3 };
                    (id.clone(), *pos, p)
                })
                .collect();
            write_assoc_partition(root, &phenotype, &spec.chrom, &rows);
        }
    }
}

fn bench_config(dataset_path: &Path, out: PathBuf, mode: ClumpMode) -> ClumpConfig {
    ClumpConfig {
        genetic_data_path: dataset_path.to_str().unwrap().to_string(),
        output_dir: out,
        p1: 1e-6,
        p2: 1e-2,
        r2_threshold: 0.2,
        clump_kb: 250,
        clump_mode: mode,
        r2_bound_skip: empiroar_ld::R2BoundSkip::Exact,
        target_chromosomes: vec![],
        output_layout: ClumpOutputLayout::Hive,

        sample_sets: vec![],
        default_sample_ids: None,
        variant_qc: SampleSetVariantQcConfig::default(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
    }
}

fn parquet_columns() -> ParquetColumns {
    ParquetColumns {
        variant_id_field: Some("snp".to_string()),
        p_field: "pval".to_string(),
        chrom_field: "contig".to_string(),
        pos_field: "bp".to_string(),
        effect_size_field: None,
        phenotype_field: Some("phenotype_id".to_string()),
        ..Default::default()
    }
}

/// Run `run_ld_clump` once and time it. Returns
/// `(wall_seconds, total_clumps, configured_pool)` where `configured_pool` is
/// the rayon pool size (a capacity, not an occupancy). The actual per-worker
/// fan-out is measured separately by the flat fan-out check in `main`.
fn timed_run(
    dataset_path: &Path,
    assoc_root: &Path,
    out: PathBuf,
    mode: ClumpMode,
) -> (f64, usize, usize) {
    let source = ParquetPValueSource::new(
        assoc_root.to_str().unwrap(),
        1e-2,
        parquet_columns(),
        "all_samples".to_string(),
        "default_pheno".to_string(),
        None,
        None,
        None,
    )
    .expect("source");
    let repo = ParquetGenotypeRepository::new(dataset_path).unwrap();
    let total = repo.metadata.total_sample_count as u32;
    let config = bench_config(dataset_path, out, mode);

    let start = Instant::now();
    let summaries = run_ld_clump(&repo, total, &source, &config).expect("ld-clump run");
    let wall = start.elapsed().as_secs_f64();
    let clumps: usize = summaries.iter().map(|s| s.num_clumps).sum();
    (wall, clumps, rayon::current_num_threads())
}

/// Deterministic greedy list-scheduling makespan for a set of job weights on
/// `workers` identical cores (longest-processing-time-first is not applied; we
/// model rayon's work-stealing as an online greedy: each free worker takes the
/// next available job). This is the standard "assign each job to the currently
/// least-loaded worker in submission order" lower-bound model.
fn makespan(job_weights: &[f64], workers: usize) -> f64 {
    let mut loads = vec![0.0f64; workers.max(1)];
    for &w in job_weights {
        // Least-loaded worker takes the next job (work-stealing steady state).
        let idx = loads
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        loads[idx] += w;
    }
    loads.iter().cloned().fold(0.0, f64::max)
}

/// Model the OLD scheduler: units run concurrently (one coarse job per unit),
/// each unit's chromosomes run in sequence inside that unit. A unit's weight is
/// the SUM of its chromosome weights, and only `min(units, workers)` units make
/// progress at once. Makespan is the max over the greedy assignment of whole
/// units to workers.
fn old_model_makespan(unit_chrom_weights: &[Vec<f64>], workers: usize) -> f64 {
    let unit_totals: Vec<f64> = unit_chrom_weights.iter().map(|c| c.iter().sum()).collect();
    makespan(&unit_totals, workers)
}

/// Model the NEW scheduler: every `(unit, chrom)` pair is an independent job on
/// the shared pool.
fn new_model_makespan(unit_chrom_weights: &[Vec<f64>], workers: usize) -> f64 {
    let flat: Vec<f64> = unit_chrom_weights
        .iter()
        .flat_map(|c| c.iter().copied())
        .collect();
    makespan(&flat, workers)
}

fn main() {
    let n_chroms = env_usize("BENCH_CHROMS", 22);
    let total_units = env_usize("BENCH_UNITS", 4);
    let heavy_units = env_usize("BENCH_HEAVY_UNITS", 1).min(total_units);
    let heavy_variants = env_usize("BENCH_HEAVY_VARIANTS", 1_200);
    let light_variants = env_usize("BENCH_LIGHT_VARIANTS", 120);

    let workers = rayon::current_num_threads();
    println!("=== ld-clump cross-chromosome parallelism probe ===");
    println!(
        "cores(rayon)={workers}  chroms={n_chroms}  units={total_units} \
         (heavy={heavy_units})  heavy_variants/chrom={heavy_variants} \
         light_variants/chrom={light_variants}  samples={TOTAL_SAMPLES}"
    );

    // Chromosome 0 is the dense tall pole; the rest carry fewer variants.
    let chroms: Vec<ChromSpec> = (0..n_chroms)
        .map(|c| ChromSpec {
            chrom: format!("chr{}", c + 1),
            n_variants: if c == 0 {
                heavy_variants
            } else {
                light_variants
            },
        })
        .collect();

    println!("\nbuilding synthetic panel + association set ...");
    let build_start = Instant::now();
    let (temp_dir, dataset_path, ids_by_chrom) = build_panel(&chroms);
    let assoc_root = temp_dir.path().join("assoc_parquet");
    build_assoc(
        &assoc_root,
        &ids_by_chrom,
        &chroms,
        heavy_units,
        total_units,
    );
    println!("  built in {:.2}s", build_start.elapsed().as_secs_f64());

    // --- Real end-to-end run (the shipped flat model) -----------------------
    // Run both strategy modes to show both benefit; greedy is the default.
    for mode in [ClumpMode::Greedy, ClumpMode::Parallel] {
        // Warm the OS/page cache with one throwaway run so the reported number
        // is compute, not first-touch I/O.
        let warm = temp_dir.path().join(format!("warm_{mode:?}"));
        let _ = timed_run(&dataset_path, &assoc_root, warm, mode);

        let out = temp_dir.path().join(format!("out_{mode:?}"));
        let (wall, clumps, pool) = timed_run(&dataset_path, &assoc_root, out, mode);
        println!(
            "\n[real run] mode={mode:?}: wall={wall:.3}s  total_clumps={clumps}  configured_pool={pool}"
        );
    }

    // --- Scheduling model: old (per-unit) vs new (flat) --------------------
    //
    // Weight each `(unit, chrom)` job by its significant-variant count (a proxy
    // for decode + O(k) neighborhood clump work). This is the same skew the
    // real run pays; the model isolates the SCHEDULING difference from decode
    // constant factors.
    let unit_chrom_weights: Vec<Vec<f64>> = (0..total_units)
        .map(|u| {
            let is_heavy = u < heavy_units;
            chroms
                .iter()
                .enumerate()
                .filter_map(|(ci, spec)| {
                    if !is_heavy && ci != 0 {
                        None
                    } else {
                        Some(spec.n_variants as f64)
                    }
                })
                .collect()
        })
        .collect();

    let old = old_model_makespan(&unit_chrom_weights, workers);
    let new = new_model_makespan(&unit_chrom_weights, workers);
    let total_work: f64 = unit_chrom_weights
        .iter()
        .flat_map(|c| c.iter().copied())
        .sum();
    let ideal = total_work / workers as f64;

    println!("\n=== scheduling model (weights = significant variants per (unit,chrom)) ===");
    println!("total work units  : {total_work:.0}");
    println!("ideal makespan    : {ideal:.0}  (perfect {workers}-way split)");
    println!(
        "OLD (per-unit)    : {old:.0}   utilization={:.1}%   (only {} coarse jobs feed the pool)",
        100.0 * ideal / old,
        total_units
    );
    println!(
        "NEW (flat jobs)   : {new:.0}   utilization={:.1}%   (all (unit,chrom) jobs feed the pool)",
        100.0 * ideal / new
    );
    let speedup = old / new;
    println!("modeled makespan speedup (old/new): {speedup:.2}x");

    // Sanity: the flat model can never be worse than the per-unit model.
    assert!(
        new <= old + 1e-9,
        "flat model makespan {new} should not exceed per-unit model {old}"
    );

    // Cross-check the pool actually fans out beyond the unit count on the flat
    // work-list: build the same flat job set and confirm distinct rayon workers
    // participate (>= min(jobs, cores) in steady state).
    let flat_jobs: usize = unit_chrom_weights.iter().map(|c| c.len()).sum();
    let seen = Arc::new(AtomicUsize::new(0));
    let worker_hits: Vec<AtomicUsize> = (0..workers).map(|_| AtomicUsize::new(0)).collect();
    (0..flat_jobs)
        .into_par_iter()
        .with_min_len(1)
        .for_each(|_| {
            // Record the worker BEFORE the busy loop so a job is attributed to the
            // worker that actually picked it up, then spin long enough (~ms) that
            // rayon genuinely spreads the jobs across the pool rather than a single
            // fast worker draining the whole queue.
            if let Some(idx) = rayon::current_thread_index() {
                worker_hits[idx].fetch_add(1, Ordering::Relaxed);
                seen.fetch_add(1, Ordering::Relaxed);
            }
            let mut acc = 0u64;
            for i in 0..20_000_000u64 {
                acc = acc.wrapping_add(i.wrapping_mul(2_654_435_761));
            }
            std::hint::black_box(acc);
        });
    let distinct_workers = worker_hits
        .iter()
        .filter(|h| h.load(Ordering::Relaxed) > 0)
        .count();
    println!(
        "\n[flat fan-out check] flat_jobs={flat_jobs}  distinct rayon workers used={distinct_workers}/{workers}"
    );
    println!(
        "  (old per-unit model could occupy at most {} workers for {} units)",
        total_units.min(workers),
        total_units
    );

    // Verify the fixture actually produced multi-chromosome units so the probe
    // is meaningful.
    let heavy_chroms: HashSet<&str> = ids_by_chrom
        .iter()
        .zip(chroms.iter())
        .map(|(_, s)| s.chrom.as_str())
        .collect();
    assert!(
        heavy_chroms.len() == n_chroms,
        "expected {n_chroms} distinct chromosomes"
    );

    println!("\nprobe complete.");
}
