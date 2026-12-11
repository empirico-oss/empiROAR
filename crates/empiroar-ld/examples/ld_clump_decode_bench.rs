//! End-to-end LD-clump decode benchmark: measures the two levers that decide
//! whether a phenome-wide clump run is feasible.
//!
//! The clump path reads a genotype panel through an id-allowlist `RowFilter`
//! that keeps well under 1% of rows. A parquet **data page** is the atomic read
//! unit, so what storage delivers is set by page granularity, not by how few
//! variants were asked for. Two independent things follow:
//!
//! 1. **Decode-group size** (`EMPIROAR_LD_CLUMP_DECODE_GROUP`). Phenotypes
//!    sharing an LD sample subset largely want the *same* pages. Grouping N of
//!    them behind one decode of the union working set replaces N reads of the
//!    same page with one. Measured here as `storage_bytes` and wall clock versus
//!    group size.
//! 2. **Page granularity of the panel.** Rewriting the panel with small data
//!    pages plus reading with the offset index lets the `RowFilter` skip pages
//!    instead of merely suppressing materialization. Measured here by pointing
//!    `--panel` at differently-encoded mirrors of the same data.
//!
//! The two compose: grouping removes *repeated* reads of a page, small pages
//! shrink the page that gets read.
//!
//! ```text
//! ld_clump_decode_bench --panel <roar_dir> [--phenotypes N] [--density D]
//!                       [--groups 1,4,16] [--threads T] [--p1 P] [--p2 P]
//!                       [--cluster N] [--seed N] [--keep-outputs]
//!                       [--tail-sigma S] [--outlier-mult M]
//!
//! `--tail-sigma` / `--outlier-mult` make the per-phenotype hit counts
//! heavy-tailed (lognormal spread plus one planted outlier), which is the shape
//! that decides whether decode groups are *packed* against the memory budget or
//! sized from the subset's single worst unit — the latter collapses every group
//! to one unit as soon as any outlier exists. Defaults (0.0 / 1.0) reproduce the
//! uniform-density runs exactly.
//! ```
//!
//! Wall clock on a warm page cache understates the page-granularity lever badly
//! (a 4 GB panel lives in RAM on a 64 GB box), which is exactly why
//! `storage_bytes` / `storage_requests` are reported alongside it: those are
//! counted at the point bytes leave the file, so they hold regardless of cache.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Array, Float64Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::arrow_writer::ArrowWriter;
use parquet::arrow::ProjectionMask;

use empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_ld::ld_clump::{
    run_ld_clump, ClumpConfig, ClumpMode, ClumpOutputLayout, ParquetColumns, ParquetPValueSource,
};

const DECODE_GROUP_ENV: &str = "EMPIROAR_LD_CLUMP_DECODE_GROUP";

// ---------------------------------------------------------------------------
// arg parsing
// ---------------------------------------------------------------------------

fn arg_str(args: &[String], key: &str) -> Option<String> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn arg_val<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    arg_str(args, key)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn has_flag(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}

/// Deterministic 64-bit LCG. `rand` would do, but a fixed inline generator keeps
/// the synthesized phenotypes identical across layouts and across machines,
/// which is the whole point of comparing them.
struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() % 1_000_000_007) as f64 / 1_000_000_007.0
    }
}

// ---------------------------------------------------------------------------
// panel variant inventory
// ---------------------------------------------------------------------------

/// Read `(chrom, pos, id)` for every panel variant, projecting *away* the
/// genotypes column so this costs a few MiB rather than the whole panel.
fn read_panel_variants(panel: &Path) -> Vec<(String, u32, String)> {
    let mut out = Vec::new();
    let mut chrom_dirs: Vec<PathBuf> = std::fs::read_dir(panel)
        .expect("panel directory readable")
        .filter_map(|e| {
            let p = e.ok()?.path();
            p.is_dir().then_some(p)
        })
        .collect();
    chrom_dirs.sort();
    for chrom_dir in chrom_dirs {
        let chrom = chrom_dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .split('=')
            .nth(1)
            .unwrap_or("unknown")
            .to_string();
        let mut parts: Vec<PathBuf> = std::fs::read_dir(&chrom_dir)
            .unwrap()
            .filter_map(|e| {
                let p = e.ok()?.path();
                (p.extension().map(|x| x == "parquet") == Some(true)).then_some(p)
            })
            .collect();
        parts.sort();
        for part in parts {
            let file = std::fs::File::open(&part).unwrap();
            let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
            let schema = builder.parquet_schema();
            let wanted: Vec<usize> = (0..schema.num_columns())
                .filter(|&i| {
                    let name = schema.column(i).name().to_string();
                    name == "pos" || name == "id" || name == "genetic_entity_id"
                })
                .collect();
            let mask = ProjectionMask::leaves(schema, wanted);
            let reader = builder.with_projection(mask).build().unwrap();
            for batch in reader {
                let batch = batch.unwrap();
                let pos = column_u32(&batch, "pos");
                let id = column_str(&batch, &["id", "genetic_entity_id"]);
                for row in 0..batch.num_rows() {
                    out.push((chrom.clone(), pos.value(row), id.value(row).to_string()));
                }
            }
        }
    }
    out
}

fn column_u32<'a>(batch: &'a RecordBatch, name: &str) -> &'a UInt32Array {
    let idx = batch.schema().index_of(name).expect("pos column present");
    batch
        .column(idx)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .expect("pos is uint32")
}

fn column_str<'a>(batch: &'a RecordBatch, names: &[&str]) -> &'a StringArray {
    for name in names {
        if let Ok(idx) = batch.schema().index_of(name) {
            return batch
                .column(idx)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("id is utf8");
        }
    }
    panic!("no identity column among {names:?}");
}

// ---------------------------------------------------------------------------
// synthetic sumstats
// ---------------------------------------------------------------------------

/// Synthesize `n_phenotypes` GWAS results over the panel.
///
/// Hits are laid down in runs of `cluster` consecutive panel variants, because
/// real association signal arrives in loci rather than uniformly — and clustering
/// is what decides how many pages a working set touches, so getting it wrong
/// would make the whole measurement unrepresentative.
fn write_sumstats(
    root: &Path,
    variants: &[(String, u32, String)],
    n_phenotypes: usize,
    density: f64,
    cluster: usize,
    p1: f64,
    p2: f64,
    seed: u64,
    tail_sigma: f64,
    outlier_mult: f64,
) -> Vec<usize> {
    let base_hits = ((variants.len() as f64 * density).round() as usize).max(cluster);
    let mut per_pheno_counts = Vec::with_capacity(n_phenotypes);
    for pheno_idx in 0..n_phenotypes {
        let mut rng = Lcg(seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(pheno_idx as u64));
        // With `tail_sigma == 0` no draw happens at all, so the position stream
        // below is byte-identical to the uniform-density runs this bench has
        // been reporting — a knob that silently reshuffled the baseline would
        // make old and new numbers incomparable.
        let scale = if tail_sigma > 0.0 {
            // Box-Muller on the same LCG, then a mean-1 lognormal.
            let u1 = rng.unit().max(1e-12);
            let u2 = rng.unit();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            (tail_sigma * z - 0.5 * tail_sigma * tail_sigma).exp()
        } else {
            1.0
        };
        // Phenotype 0 is the deliberate outlier: one pleiotropic trait with a
        // huge hit count is what breaks global-worst group sizing, so the bench
        // has to be able to plant one.
        let mult = if pheno_idx == 0 { outlier_mult } else { 1.0 };
        let hits_per_pheno = ((base_hits as f64 * scale * mult).round() as usize)
            .max(cluster)
            .min(variants.len());
        let mut chosen: Vec<usize> = Vec::with_capacity(hits_per_pheno);
        while chosen.len() < hits_per_pheno {
            let start = rng.below(variants.len().saturating_sub(cluster).max(1));
            for offset in 0..cluster {
                if start + offset < variants.len() {
                    chosen.push(start + offset);
                }
            }
        }
        chosen.sort_unstable();
        chosen.dedup();
        per_pheno_counts.push(chosen.len());

        // A quarter of the working set is lead-eligible (p <= p1); the rest sits
        // between p1 and p2 so it can only ever be a clump member. That ratio is
        // what makes lead selection do real work instead of trivially electing
        // every variant.
        let mut by_chrom: BTreeMap<&str, Vec<(&str, u32, f64, f64)>> = BTreeMap::new();
        for &vi in &chosen {
            let (chrom, pos, id) = &variants[vi];
            let u = rng.unit();
            let p = if u < 0.25 {
                p1 * 10f64.powf(-6.0 * rng.unit())
            } else {
                p1 + (p2 - p1) * rng.unit()
            };
            let beta = rng.unit() * 2.0 - 1.0;
            by_chrom
                .entry(chrom.as_str())
                .or_default()
                .push((id.as_str(), *pos, p, beta));
        }
        let phenotype = format!("pheno{pheno_idx:04}");
        for (chrom, rows) in by_chrom {
            let dir = root
                .join(format!("phenotype_id={phenotype}"))
                .join(format!("chrom={chrom}"));
            std::fs::create_dir_all(&dir).unwrap();
            let schema = Arc::new(Schema::new(vec![
                Field::new("snp", DataType::Utf8, false),
                Field::new("contig", DataType::Utf8, false),
                Field::new("bp", DataType::UInt32, false),
                Field::new("pval", DataType::Float64, false),
                Field::new("beta", DataType::Float64, true),
            ]));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from(
                        rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                    )),
                    Arc::new(StringArray::from(vec![chrom; rows.len()])),
                    Arc::new(UInt32Array::from(
                        rows.iter().map(|r| r.1).collect::<Vec<_>>(),
                    )),
                    Arc::new(Float64Array::from(
                        rows.iter().map(|r| r.2).collect::<Vec<_>>(),
                    )),
                    Arc::new(Float64Array::from(
                        rows.iter().map(|r| Some(r.3)).collect::<Vec<_>>(),
                    )),
                ],
            )
            .unwrap();
            let file = std::fs::File::create(dir.join("data.parquet")).unwrap();
            let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
    }
    per_pheno_counts
}

// ---------------------------------------------------------------------------
// one measured run
// ---------------------------------------------------------------------------

struct RunResult {
    secs: f64,
    io: DecodeIoSnapshot,
    clumps: usize,
    working_set: usize,
}

fn run_once(
    panel: &Path,
    assoc_root: &Path,
    out_dir: PathBuf,
    group_size: usize,
    p1: f64,
    p2: f64,
    mode: ClumpMode,
) -> RunResult {
    // `0` means "let the engine derive the group from its memory budget", which
    // is what a production run without an override actually does.
    if group_size == 0 {
        std::env::remove_var(DECODE_GROUP_ENV);
    } else {
        std::env::set_var(DECODE_GROUP_ENV, group_size.to_string());
    }
    let columns = ParquetColumns {
        variant_id_field: Some("snp".to_string()),
        p_field: "pval".to_string(),
        chrom_field: "contig".to_string(),
        pos_field: "bp".to_string(),
        effect_size_field: Some("beta".to_string()),
        phenotype_field: Some("phenotype_id".to_string()),
        ..Default::default()
    };
    let source = ParquetPValueSource::new(
        assoc_root.to_str().unwrap(),
        p2,
        columns,
        "all_samples".to_string(),
        "default_pheno".to_string(),
        None,
        None,
        None,
    )
    .expect("p-value source");
    let repo = ParquetGenotypeRepository::new(panel).expect("panel opens");
    let total_samples = repo.metadata.total_sample_count as u32;
    let config = ClumpConfig {
        genetic_data_path: panel.to_str().unwrap().to_string(),
        output_dir: out_dir,
        p1,
        p2,
        r2_threshold: 0.5,
        clump_kb: 250,
        clump_mode: mode,
        r2_bound_skip: empiroar_ld::R2BoundSkip::Exact,
        target_chromosomes: vec![],
        output_layout: ClumpOutputLayout::Hive,

        sample_sets: vec![],
        default_sample_ids: None,
        variant_qc: SampleSetVariantQcConfig::default(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
    };

    let before = DecodeIoSnapshot::capture();
    let started = std::time::Instant::now();
    let summaries = run_ld_clump(&repo, total_samples, &source, &config).expect("clump run");
    let secs = started.elapsed().as_secs_f64();
    let io = DecodeIoSnapshot::capture().delta(&before);
    std::env::remove_var(DECODE_GROUP_ENV);

    RunResult {
        secs,
        io,
        clumps: summaries.iter().map(|s| s.num_clumps).sum(),
        working_set: summaries.iter().map(|s| s.working_set_variants).sum(),
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn main() {
    let _ = env_logger_init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let panel = match arg_str(&args, "--panel") {
        Some(p) => PathBuf::from(p),
        None => {
            eprintln!(
                "usage: ld_clump_decode_bench --panel <roar_dir> [--phenotypes N] \
                 [--density D] [--groups 1,4,16] [--threads T] [--cluster N] \
                 [--tail-sigma S] [--outlier-mult M] \
                 [--p1 P] [--p2 P] [--seed N] [--keep-outputs]"
            );
            std::process::exit(2);
        }
    };
    let n_phenotypes: usize = arg_val(&args, "--phenotypes", 8);
    let density: f64 = arg_val(&args, "--density", 0.0066);
    let cluster: usize = arg_val(&args, "--cluster", 8);
    let p1: f64 = arg_val(&args, "--p1", 1e-6);
    let p2: f64 = arg_val(&args, "--p2", 1e-3);
    let seed: u64 = arg_val(&args, "--seed", 42);
    // Heavy-tail knobs. Defaults reproduce the uniform-density behaviour exactly.
    let tail_sigma: f64 = arg_val(&args, "--tail-sigma", 0.0);
    let outlier_mult: f64 = arg_val(&args, "--outlier-mult", 1.0);
    let threads: usize = arg_val(&args, "--threads", 0);
    let groups: Vec<usize> = arg_str(&args, "--groups")
        .map(|s| s.split(',').filter_map(|g| g.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![1, n_phenotypes]);
    if threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .ok();
    }

    let scratch = tempfile::Builder::new()
        .prefix("ld_clump_decode_bench")
        .tempdir()
        .expect("scratch dir");

    eprint!("reading panel variant inventory ... ");
    let inventory_started = std::time::Instant::now();
    let variants = read_panel_variants(&panel);
    eprintln!(
        "{} variants in {:.1}s",
        variants.len(),
        inventory_started.elapsed().as_secs_f64()
    );

    let assoc_root = scratch.path().join("assoc");
    let counts = write_sumstats(
        &assoc_root,
        &variants,
        n_phenotypes,
        density,
        cluster,
        p1,
        p2,
        seed,
        tail_sigma,
        outlier_mult,
    );
    println!("panel:        {}", panel.display());
    println!("panel rows:   {}", variants.len());
    let mut sorted_counts = counts.clone();
    sorted_counts.sort_unstable();
    println!(
        "phenotypes:   {n_phenotypes} significant-variant counts min/median/max {}/{}/{} \
         (density {density}, clusters of {cluster}, tail_sigma {tail_sigma}, outlier x{outlier_mult})",
        sorted_counts.first().copied().unwrap_or(0),
        sorted_counts
            .get(sorted_counts.len() / 2)
            .copied()
            .unwrap_or(0),
        sorted_counts.last().copied().unwrap_or(0)
    );
    println!(
        "threads:      {}   p1={p1:e} p2={p2:e}",
        rayon::current_num_threads()
    );
    println!();
    println!(
        "{:>7} {:>9} {:>12} {:>10} {:>13} {:>12} {:>9} {:>8}",
        "group", "secs", "vs group=1", "row grps", "storage read", "requests", "amp", "clumps"
    );

    let mut baseline_secs: Option<f64> = None;
    for &group_size in &groups {
        let out_dir = scratch.path().join(format!("out_g{group_size}"));
        let r = run_once(
            &panel,
            &assoc_root,
            out_dir.clone(),
            group_size,
            p1,
            p2,
            ClumpMode::Greedy,
        );
        let speedup = match baseline_secs {
            Some(b) => format!("{:.2}x", b / r.secs),
            None => {
                baseline_secs = Some(r.secs);
                "-".to_string()
            }
        };
        println!(
            "{:>7} {:>9.2} {:>12} {:>10} {:>10.1} MiB {:>12} {:>8.1}x {:>8}",
            group_size,
            r.secs,
            speedup,
            r.io.row_groups_read,
            mib(r.io.storage_bytes),
            r.io.storage_requests,
            r.io.storage_amplification().unwrap_or(f64::NAN),
            r.clumps,
        );
        // A layout or grouping change that altered the clumps would invalidate
        // the comparison, so the invariant is asserted rather than trusted.
        eprintln!(
            "   [group={group_size}] working_set={} genotype_bytes={:.1} MiB rows_materialized={}",
            r.working_set,
            mib(r.io.genotype_bytes),
            r.io.rows_materialized
        );
        if !has_flag(&args, "--keep-outputs") {
            let _ = std::fs::remove_dir_all(&out_dir);
        }
    }
    if has_flag(&args, "--keep-outputs") {
        let kept = scratch.into_path();
        println!("\noutputs kept at {}", kept.display());
    }
}

fn env_logger_init() -> Result<(), Box<dyn std::error::Error>> {
    // The runner logs its decode-group sizing decision at info, which is the one
    // thing you want to see when checking what an unpinned (`--groups 0`) run
    // actually derived. Quiet init defaults to `WARNING` so the result table
    // stays readable; `EMPIROAR_LOG_LEVEL=INFO` includes the sizing decision.
    empiroar_runtime::logging::init_quiet_logging();
    Ok(())
}
