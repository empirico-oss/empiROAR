//! KING pair-accumulation microbenchmark (dense vs hybrid).
//!
//! Times [`DenseAccumulator`] and [`HybridAccumulator`] through
//! [`PairCountAccumulator`] on in-memory Roar genotypes. No I/O. Rows are
//! appended to the history TSV; existing baseline rows are kept.
//!
//! ```text
//! cargo run --release -p empiroar-genetic-utils --example king_pair_microbench --features king-bench
//! ```

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::king_counts::KingCounts;
use empiroar_genetic_utils::{DenseAccumulator, HybridAccumulator, PairCountAccumulator};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const N_VARIANTS: usize = 8192;
const SAMPLE_GRID: [usize; 3] = [500, 1000, 2000];
const RARE_FRACTIONS: [f64; 2] = [0.0, 0.9];
const EXTRA_SPARSE_N: usize = 4000;
const EXTRA_SPARSE_RF: f64 = 0.9;
const SEED: u64 = 0x4B_49_4E_47; // "KING"
const TSV_HEADER: &str = "git_sha\tpath\tn_samples\tn_variants\trare_fraction\taccumulate_ms\tfold_ms\ttotal_ms\tthreads\tnotes";

struct Row {
    git_sha: String,
    path: &'static str,
    n_samples: usize,
    n_variants: usize,
    rare_fraction: f64,
    accumulate_ms: f64,
    fold_ms: f64,
    total_ms: f64,
    threads: usize,
    notes: String,
}

impl Row {
    fn tsv_line(&self) -> String {
        format!(
            "{}\t{}\t{}\t{}\t{:.1}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}",
            self.git_sha,
            self.path,
            self.n_samples,
            self.n_variants,
            self.rare_fraction,
            self.accumulate_ms,
            self.fold_ms,
            self.total_ms,
            self.threads,
            self.notes
        )
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn default_tsv_path() -> PathBuf {
    repo_root().join("tests/end_to_end_tests/benchmarks/king/baselines/empiroar_history.tsv")
}

fn git_sha() -> String {
    let output = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output();
    match output {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).trim().to_string(),
        _ => "unknown".to_string(),
    }
}

fn rustc_notes() -> String {
    let rustc = Command::new("rustc")
        .arg("-vV")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_default();
    let mut release = String::from("unknown");
    let mut host = String::from("unknown");
    for line in rustc.lines() {
        if let Some(v) = line.strip_prefix("release: ") {
            release = v.trim().to_string();
        }
        if let Some(v) = line.strip_prefix("host: ") {
            host = v.trim().to_string();
        }
    }
    format!("rustc={release} target={host}")
}

/// Rare: 1–5 non-ref carriers. Dense-ish: HWE-like with allele frequency 0.25.
fn build_variants(
    n_samples: usize,
    n_variants: usize,
    rare_fraction: f64,
) -> Vec<ETXRoaringGenotype> {
    let mut rng =
        StdRng::seed_from_u64(SEED ^ (n_samples as u64) ^ ((rare_fraction * 1000.0) as u64));
    let n_rare = ((n_variants as f64) * rare_fraction).round() as usize;
    (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            if v < n_rare {
                let max_carriers = 5.min(n_samples);
                let n_carriers = rng.gen_range(1..=max_carriers);
                let mut chosen = HashSet::with_capacity(n_carriers);
                while chosen.len() < n_carriers {
                    chosen.insert(rng.gen_range(0..n_samples as u32));
                }
                for s in chosen {
                    if rng.gen_bool(0.9) {
                        g.hets.add(s);
                    } else {
                        g.encoded_homs.add(s);
                    }
                }
            } else {
                // p=0.25 → P(alt-hom)=0.0625, P(het)=0.375; ~1% missing.
                for s in 0..n_samples {
                    let r: f64 = rng.gen();
                    if r < 0.01 {
                        g.missings.add(s as u32);
                    } else if r < 0.01 + 0.0625 {
                        g.encoded_homs.add(s as u32);
                    } else if r < 0.01 + 0.0625 + 0.375 {
                        g.hets.add(s as u32);
                    }
                }
            }
            g
        })
        .collect()
}

fn time_accumulate_and_fold<A: PairCountAccumulator>(
    mut acc: A,
    variants: &[ETXRoaringGenotype],
) -> (f64, f64, Vec<KingCounts>) {
    let t = Instant::now();
    for geno in variants {
        acc.accumulate_variant(geno);
    }
    let accumulate_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let counts = acc.finish();
    let fold_ms = t.elapsed().as_secs_f64() * 1e3;
    black_box(&counts);
    (accumulate_ms, fold_ms, counts)
}

fn grid_cells() -> Vec<(usize, f64)> {
    let mut cells = Vec::new();
    for n_samples in SAMPLE_GRID {
        for rare_fraction in RARE_FRACTIONS {
            cells.push((n_samples, rare_fraction));
        }
    }
    cells.push((EXTRA_SPARSE_N, EXTRA_SPARSE_RF));
    cells
}

fn ensure_tsv_header(tsv_path: &std::path::Path) {
    if let Some(parent) = tsv_path.parent() {
        fs::create_dir_all(parent).expect("create baselines dir");
    }
    if !tsv_path.exists() {
        fs::write(tsv_path, format!("{TSV_HEADER}\n")).expect("write tsv header");
        return;
    }
    let existing = fs::read_to_string(tsv_path).unwrap_or_default();
    if existing.is_empty() {
        fs::write(tsv_path, format!("{TSV_HEADER}\n")).expect("write tsv header");
    }
}

fn append_row(tsv_path: &std::path::Path, row: &Row) {
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(tsv_path)
        .expect("open history tsv");
    writeln!(f, "{}", row.tsv_line()).expect("append history row");
}

fn main() {
    let sha = git_sha();
    let rustc = rustc_notes();
    let threads = 1usize;
    let tsv_path = default_tsv_path();
    ensure_tsv_header(&tsv_path);

    eprintln!(
        "KING pair microbench  n_variants={N_VARIANTS}  paths=dense,hybrid  threads={threads}  {rustc}"
    );
    eprintln!(
        "skip n_samples={EXTRA_SPARSE_N} rare_fraction=0.0 (dense residual ~5 min; existing baseline kept)"
    );
    println!("{TSV_HEADER}");

    for (n_samples, rare_fraction) in grid_cells() {
        eprintln!(
            "building n_samples={n_samples} n_variants={N_VARIANTS} rare_fraction={rare_fraction:.1} ..."
        );
        let variants = build_variants(n_samples, N_VARIANTS, rare_fraction);

        eprintln!("accumulating dense...");
        let (dense_acc_ms, dense_fold_ms, dense_counts) =
            time_accumulate_and_fold(DenseAccumulator::new(n_samples), &variants);
        eprintln!("accumulating hybrid...");
        let (hybrid_acc_ms, hybrid_fold_ms, hybrid_counts) =
            time_accumulate_and_fold(HybridAccumulator::new(n_samples), &variants);

        assert_eq!(
            dense_counts, hybrid_counts,
            "packed KingCounts mismatch n_samples={n_samples} rare_fraction={rare_fraction}"
        );
        let notes = format!("{rustc} equal=yes");

        let dense_row = Row {
            git_sha: sha.clone(),
            path: "dense",
            n_samples,
            n_variants: N_VARIANTS,
            rare_fraction,
            accumulate_ms: dense_acc_ms,
            fold_ms: dense_fold_ms,
            total_ms: dense_acc_ms + dense_fold_ms,
            threads,
            notes: notes.clone(),
        };
        let hybrid_row = Row {
            git_sha: sha.clone(),
            path: "hybrid",
            n_samples,
            n_variants: N_VARIANTS,
            rare_fraction,
            accumulate_ms: hybrid_acc_ms,
            fold_ms: hybrid_fold_ms,
            total_ms: hybrid_acc_ms + hybrid_fold_ms,
            threads,
            notes,
        };
        println!("{}", dense_row.tsv_line());
        println!("{}", hybrid_row.tsv_line());
        eprintln!(
            "  dense  accumulate_ms={:.3} fold_ms={:.3} total_ms={:.3}",
            dense_row.accumulate_ms, dense_row.fold_ms, dense_row.total_ms
        );
        eprintln!(
            "  hybrid accumulate_ms={:.3} fold_ms={:.3} total_ms={:.3}",
            hybrid_row.accumulate_ms, hybrid_row.fold_ms, hybrid_row.total_ms
        );
        append_row(&tsv_path, &dense_row);
        append_row(&tsv_path, &hybrid_row);
    }

    eprintln!("appended rows to {}", tsv_path.display());
}
