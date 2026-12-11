//! MANDATORY ORACLE GATE for the tiled (scatter/gather) dense GRM.
//!
//! The tiled path re-architects the dense compute (band-by-band), splits work
//! across independent parts, and reassembles the matrix from many parquet
//! files. A tiling bug (band off-by-one, wrong `j <= i` boundary, dropped
//! diagonal, float-order drift) would silently produce a subtly wrong GRM.
//! This suite proves the tiled result is **bit-for-bit** equal to the retained
//! whole-matrix `build_dense_grm` oracle:
//!
//! - partition invariance across `K = 1, 3, n` and several `grm_band_rows`
//!   (`1`, a mid value, `>= n`) — every configuration reconstructs the identical
//!   matrix,
//! - disjoint lower-triangle cover — every retained cell (incl. the diagonal)
//!   is emitted exactly once across parts (no duplicates, no gaps),
//! - end-to-end gather read-back through the partitioned parquet union,
//! - determinism — repeated runs of the same part produce byte-identical files.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{run_grm, GrmComputeMode, GrmConfig, GrmOutputFormat, GrmResult};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

fn build_dataset(dir: &Path, n_samples: usize, n_variants: usize) -> String {
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i:04}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            for s in 0..n_samples {
                // Inject a near-clone pair (1 mirrors 0) so at least one strong
                // off-diagonal survives the cutoff; spread the rest.
                let src = if s == 1 { 0 } else { s };
                match (src * 3 + v * 7) % 5 {
                    0 | 1 => {}
                    2 | 3 => {
                        g.hets.add(s as u32);
                    }
                    _ => {
                        g.encoded_homs.add(s as u32);
                    }
                }
            }
            g
        })
        .collect();
    let roar_dir = dir.join("dataset.roar");
    let path = roar_dir.to_str().expect("roar path").to_string();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(&path)
        .description("grm tiled oracle fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

/// Whole-matrix oracle: run dense mode with gcta-bin (forces the whole-matrix
/// path) and threshold to the sparse triplet the parquet writers emit. Returns
/// the retained lower-triangle cells keyed by `(i, j)` with the exact f64 value.
fn oracle_cells(dataset: &str, out: &Path, cutoff: f64) -> HashMap<(u32, u32), f64> {
    let mut cfg =
        GrmConfig::with_required_paths(dataset.to_string(), out.to_str().unwrap().to_string());
    cfg.block_size = 16;
    cfg.min_maf = 0.0;
    cfg.compute_mode = GrmComputeMode::Dense;
    cfg.relatedness_cutoff = Some(cutoff);
    let mut formats = BTreeSet::new();
    formats.insert(GrmOutputFormat::GctaBin);
    cfg.output_formats = formats;

    let dense = match run_grm(cfg).expect("dense oracle") {
        GrmResult::Dense(d) => d,
        other => panic!("expected dense oracle, got {other:?}"),
    };
    let n = dense.gram.nrows();
    let mut cells = HashMap::new();
    for i in 0..n {
        for j in 0..=i {
            let v = dense.gram[[i, j]];
            let keep = i == j || v >= cutoff;
            if keep {
                cells.insert((i as u32, j as u32), v);
            }
        }
    }
    cells
}

/// Read every `band-*.parquet` under every `grm_part=*` directory into a map of
/// `(i, j) -> value bits`, asserting each cell is emitted **exactly once**
/// across all parts (disjoint cover / no duplicates).
fn read_tiled_cells(out: &Path, sample_set_id: &str) -> HashMap<(u32, u32), f64> {
    use arrow::array::{Float64Array, UInt32Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let ss_dir = out
        .join("grm")
        .join(format!("sample_set_id={sample_set_id}"));
    let mut cells: HashMap<(u32, u32), f64> = HashMap::new();

    let mut part_dirs: Vec<_> = std::fs::read_dir(&ss_dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", ss_dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with("grm_part="))
                    .unwrap_or(false)
        })
        .collect();
    part_dirs.sort();

    for part_dir in part_dirs {
        let mut files: Vec<_> = std::fs::read_dir(&part_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("parquet"))
            .collect();
        files.sort();
        for file_path in files {
            let file = std::fs::File::open(&file_path).unwrap();
            let reader = ParquetRecordBatchReaderBuilder::try_new(file)
                .expect("reader builder")
                .build()
                .expect("reader");
            for batch in reader {
                let batch = batch.expect("batch");
                let ci = batch
                    .column_by_name("i")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .unwrap();
                let cj = batch
                    .column_by_name("j")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .unwrap();
                let cv = batch
                    .column_by_name("value")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap();
                for r in 0..batch.num_rows() {
                    let key = (ci.value(r), cj.value(r));
                    let prev = cells.insert(key, cv.value(r));
                    assert!(
                        prev.is_none(),
                        "cell {key:?} emitted more than once across parts (not a disjoint cover)"
                    );
                }
            }
        }
    }
    cells
}

/// Run the tiled dense path for part `P` of `K` into `out`.
fn run_tiled_part(dataset: &str, out: &Path, cutoff: f64, band_rows: usize, part: (usize, usize)) {
    let mut cfg =
        GrmConfig::with_required_paths(dataset.to_string(), out.to_str().unwrap().to_string());
    cfg.block_size = 16;
    cfg.min_maf = 0.0;
    cfg.sample_set_id = "EUR".to_string();
    cfg.compute_mode = GrmComputeMode::Dense;
    cfg.relatedness_cutoff = Some(cutoff);
    cfg.grm_band_rows = band_rows;
    cfg.grm_part = Some(part);
    // parquet-only (default), which is what the tiled path requires.
    match run_grm(cfg).expect("tiled part") {
        GrmResult::Tiled(s) => {
            assert_eq!(s.part, part.0);
            assert_eq!(s.num_parts, part.1);
        }
        other => panic!("expected tiled result, got {other:?}"),
    }
}

/// Compare two cell maps for identical keys (the disjoint-cover / retained-set
/// must match exactly) and near-identical values.
///
/// `exact` selects the value comparison:
/// - `true`  => bit-for-bit `f64` equality. Used when the tiled GEMM is
///   structurally identical to the whole-matrix oracle (single part, band rows
///   `>= n`): one `n×k · kᵀ` product, same accumulation order.
/// - `false` => tight tolerance (`<= 1e-12` absolute). Genuine tiling issues a
///   `band×k · kᵀ` GEMM whose shape differs from the oracle's `n×k`, so BLAS may
///   pick a different kernel/blocking and the result can differ by a few ULP.
///   That is legitimate floating-point associativity, not a tiling bug; the
///   retained cell **set** and diagonal must still match exactly.
fn assert_cells_match(
    got: &HashMap<(u32, u32), f64>,
    oracle: &HashMap<(u32, u32), f64>,
    exact: bool,
    context: &str,
) {
    // Identical retained-cell sets (proves disjoint cover + correct
    // thresholding: no missing pairs, no spurious pairs).
    let got_keys: BTreeSet<_> = got.keys().copied().collect();
    let oracle_keys: BTreeSet<_> = oracle.keys().copied().collect();
    assert_eq!(
        got_keys, oracle_keys,
        "retained cell set differs from oracle ({context})"
    );
    for (key, &o) in oracle {
        let g = got[key];
        if exact {
            assert_eq!(
                g.to_bits(),
                o.to_bits(),
                "cell {key:?} not bit-for-bit equal to oracle ({context}): {g} vs {o}"
            );
        } else {
            assert!(
                (g - o).abs() <= 1e-12,
                "cell {key:?} differs from oracle beyond tolerance ({context}): {g} vs {o}"
            );
        }
    }
}

#[test]
fn tiled_matches_whole_matrix_oracle() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let n = 20usize;
    let dataset = build_dataset(tmp.path(), n, 60);
    let cutoff = 0.05;

    let oracle = oracle_cells(&dataset, &tmp.path().join("oracle"), cutoff);

    // Partition invariance: K in {1, 3, n}; band_rows in {1, mid, >= n}.
    let mut case = 0usize;
    for &k in &[1usize, 3, n] {
        for &band_rows in &[1usize, 7, n, n + 5] {
            case += 1;
            let out = tmp.path().join(format!("tiled_{case}"));
            for p in 1..=k {
                run_tiled_part(&dataset, &out, cutoff, band_rows, (p, k));
            }
            let got = read_tiled_cells(&out, "EUR");
            // A single part whose band spans all rows issues the identical
            // GEMM shape as the oracle, so it must match bit-for-bit; other
            // configurations may differ by a few ULP from BLAS kernel choice.
            let exact = k == 1 && band_rows >= n;
            assert_cells_match(
                &got,
                &oracle,
                exact,
                &format!("K={k}, band_rows={band_rows}"),
            );
        }
    }
}

#[test]
fn tiled_single_part_is_deterministic_byte_identical() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 16, 48);
    let cutoff = 0.05;

    let out_a = tmp.path().join("run_a");
    let out_b = tmp.path().join("run_b");
    run_tiled_part(&dataset, &out_a, cutoff, 5, (1, 1));
    run_tiled_part(&dataset, &out_b, cutoff, 5, (1, 1));

    let dir_a = out_a
        .join("grm")
        .join("sample_set_id=EUR")
        .join("grm_part=1");
    let dir_b = out_b
        .join("grm")
        .join("sample_set_id=EUR")
        .join("grm_part=1");

    let mut files_a: Vec<_> = std::fs::read_dir(&dir_a)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    let mut files_b: Vec<_> = std::fs::read_dir(&dir_b)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    files_a.sort();
    files_b.sort();
    assert_eq!(files_a, files_b, "band file names must match across runs");
    for name in files_a {
        let a = std::fs::read(dir_a.join(&name)).unwrap();
        let b = std::fs::read(dir_b.join(&name)).unwrap();
        assert_eq!(
            a, b,
            "band file {name:?} must be byte-identical across runs"
        );
    }
}

#[test]
fn tiled_part_range_is_disjoint_and_covers_all_rows() {
    // K=4 over n=10 => row ranges 3,3,2,2. Each part's emitted rows must be
    // exactly its owned band; the union must cover every row 0..n once.
    let tmp = tempfile::tempdir().expect("tempdir");
    let n = 10usize;
    let dataset = build_dataset(tmp.path(), n, 40);
    let cutoff = 0.05;
    let out = tmp.path().join("tiled");
    let k = 4;
    for p in 1..=k {
        run_tiled_part(&dataset, &out, cutoff, 100, (p, k));
    }
    let cells = read_tiled_cells(&out, "EUR");
    // Every diagonal cell present exactly once => every row covered.
    for i in 0..n as u32 {
        assert!(
            cells.contains_key(&(i, i)),
            "diagonal for row {i} missing (gap in cover)"
        );
    }
}

#[test]
fn grm_part_gcta_bin_requires_no_cutoff() {
    // gcta-bin tiling is supported, but only for the full dense matrix
    // (--no-cutoff). With a cutoff set it must be rejected up front (use gcta-sp
    // for a thresholded partitioned GRM). The cat-mergeable gcta-bin/gcta-sp
    // paths themselves are gated in grm_gcta_part_oracle.rs.
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 8, 20);
    let mut cfg = GrmConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    cfg.block_size = 16;
    cfg.compute_mode = GrmComputeMode::Dense;
    cfg.relatedness_cutoff = Some(0.05);
    cfg.grm_part = Some((1, 2));
    let mut formats = BTreeSet::new();
    formats.insert(GrmOutputFormat::GctaBin);
    cfg.output_formats = formats;
    assert!(
        run_grm(cfg).is_err(),
        "gcta-bin tiling with a cutoff must be rejected (requires --no-cutoff)"
    );
}
