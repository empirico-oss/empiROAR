//! MANDATORY ORACLE GATE for the tiled (scatter/gather) sparse (screen-refine)
//! GRM.
//!
//! The tiled sparse path re-architects the sparse compute: it partitions the
//! lower-triangle sample-band-pair grid across independent parts, builds the
//! screen matrix `Z` for only the bands each part touches, screens only that
//! part's band pairs, refines only that part's candidate pairs, and emits the
//! diagonal only for the sample bands each part owns — then reassembles the
//! sparse GRM from many `grm_part=<P>/*.parquet` files. A partitioning bug
//! (dropped band pair, double-counted diagonal, wrong compact-row mapping,
//! float-order drift) would silently produce a subtly wrong sparse GRM.
//!
//! This suite proves the tiled sparse result is identical to the single-process
//! sparse oracle:
//!
//! - **candidate-set equivalence** across `K = 1, 2, 3, n` and several
//!   `band_size` values — the union of parts' retained off-diagonal pairs is
//!   exactly the single-process retained set (no missing / spurious pairs),
//! - **bit-exact values** — each retained cell (off-diagonal and diagonal) is
//!   bit-for-bit equal to the single-process value (the screen selection is
//!   part-independent and the refine reduction order is fixed),
//! - **disjoint diagonal cover** — every sample's diagonal is emitted exactly
//!   once across all parts,
//! - **end-to-end gather read-back** through the partitioned parquet union,
//! - **determinism** — repeated runs of the same part produce byte-identical
//!   files.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{run_grm, GrmComputeMode, GrmConfig, GrmOutputFormat, GrmResult};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

/// Build a fixture with a planted near-clone pair (sample 1 mirrors sample 0)
/// so a strong off-diagonal survives the cutoff, plus spread structure so
/// several band pairs carry candidates.
fn build_dataset(dir: &Path, n_samples: usize, n_variants: usize) -> String {
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i:04}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            for s in 0..n_samples {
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
        .description("grm sparse tiled oracle fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

/// Base config shared by the oracle and tiled runs: fixed screen seed / marker
/// count so the candidate selection is identical across all runs.
fn base_cfg(dataset: &str, out: &Path, cutoff: f64, band_size: usize) -> GrmConfig {
    let mut cfg =
        GrmConfig::with_required_paths(dataset.to_string(), out.to_str().unwrap().to_string());
    cfg.block_size = 16;
    cfg.min_maf = 0.0;
    cfg.max_missing_rate = 1.0;
    cfg.sample_set_id = "EUR".to_string();
    cfg.compute_mode = GrmComputeMode::ScreenRefine;
    cfg.relatedness_cutoff = Some(cutoff);
    cfg.band_size = band_size;
    cfg.num_screen_markers = 10_000; // use all QC-passing markers deterministically
    cfg.screen_seed = 12345;
    cfg
}

/// Single-process sparse oracle: run screen-refine WITHOUT grm_part (the
/// original single-process path) and collect its retained cells keyed by
/// `(i, j)` with the exact f64 value (diagonals as `(i, i)`).
fn oracle_cells(
    dataset: &str,
    out: &Path,
    cutoff: f64,
    band_size: usize,
) -> HashMap<(u32, u32), f64> {
    let cfg = base_cfg(dataset, out, cutoff, band_size);
    let sparse = match run_grm(cfg).expect("sparse oracle") {
        GrmResult::Sparse(s) => s,
        other => panic!("expected sparse oracle, got {other:?}"),
    };
    let mut cells = HashMap::new();
    for (i, &d) in sparse.diagonal.iter().enumerate() {
        cells.insert((i as u32, i as u32), d);
    }
    for e in &sparse.entries {
        cells.insert((e.i as u32, e.j as u32), e.value);
    }
    cells
}

/// Read every parquet under every `grm_part=*` directory into a `(i, j) ->
/// value` map, asserting each cell is emitted **exactly once** across all parts
/// (disjoint cover / no duplicates).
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

/// Run the tiled sparse path for part `P` of `K` into `out`.
fn run_tiled_part(dataset: &str, out: &Path, cutoff: f64, band_size: usize, part: (usize, usize)) {
    let mut cfg = base_cfg(dataset, out, cutoff, band_size);
    cfg.grm_part = Some(part);
    match run_grm(cfg).expect("tiled sparse part") {
        GrmResult::TiledSparse(s) => {
            assert_eq!(s.part, part.0);
            assert_eq!(s.num_parts, part.1);
        }
        other => panic!("expected tiled sparse result, got {other:?}"),
    }
}

/// Assert the tiled cells match the oracle exactly (identical retained set +
/// bit-for-bit values). The tiled sparse GEMM issues the identical per-band
/// products as the single-process path (same screen `Z` rows, same refine
/// reduction order), so values must be bit-exact.
fn assert_cells_match(
    got: &HashMap<(u32, u32), f64>,
    oracle: &HashMap<(u32, u32), f64>,
    context: &str,
) {
    let got_keys: BTreeSet<_> = got.keys().copied().collect();
    let oracle_keys: BTreeSet<_> = oracle.keys().copied().collect();
    assert_eq!(
        got_keys, oracle_keys,
        "retained cell set differs from oracle ({context})"
    );
    for (key, &o) in oracle {
        let g = got[key];
        assert_eq!(
            g.to_bits(),
            o.to_bits(),
            "cell {key:?} not bit-for-bit equal to oracle ({context}): {g} vs {o}"
        );
    }
}

#[test]
fn tiled_sparse_matches_single_process_oracle() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let n = 20usize;
    let dataset = build_dataset(tmp.path(), n, 60);
    let cutoff = 0.05;

    let mut case = 0usize;
    for &band_size in &[1usize, 3, 8, n, n + 5] {
        // Oracle is band_size-independent in retained set/values, but recompute
        // per band_size so the single-process path uses the same banding.
        let oracle = oracle_cells(
            &dataset,
            &tmp.path().join(format!("oracle_{band_size}")),
            cutoff,
            band_size,
        );
        assert!(
            oracle.keys().any(|(i, j)| i != j),
            "fixture must retain at least one off-diagonal pair (band_size={band_size})"
        );
        for &k in &[1usize, 2, 3, n] {
            case += 1;
            let out = tmp.path().join(format!("tiled_{case}"));
            for p in 1..=k {
                run_tiled_part(&dataset, &out, cutoff, band_size, (p, k));
            }
            let got = read_tiled_cells(&out, "EUR");
            assert_cells_match(&got, &oracle, &format!("K={k}, band_size={band_size}"));
            // Every diagonal present exactly once (disjoint diagonal cover).
            for i in 0..n as u32 {
                assert!(
                    got.contains_key(&(i, i)),
                    "diagonal for sample {i} missing (gap in diagonal cover): K={k}, band_size={band_size}"
                );
            }
        }
    }
}

#[test]
fn tiled_sparse_part_is_deterministic_byte_identical() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 16, 48);
    let cutoff = 0.05;
    let band_size = 5;

    let out_a = tmp.path().join("run_a");
    let out_b = tmp.path().join("run_b");
    // Use K=3 and check every part's files are byte-identical across runs.
    let k = 3;
    for p in 1..=k {
        run_tiled_part(&dataset, &out_a, cutoff, band_size, (p, k));
        run_tiled_part(&dataset, &out_b, cutoff, band_size, (p, k));
    }

    for p in 1..=k {
        let dir_a = out_a
            .join("grm")
            .join("sample_set_id=EUR")
            .join(format!("grm_part={p}"));
        let dir_b = out_b
            .join("grm")
            .join("sample_set_id=EUR")
            .join(format!("grm_part={p}"));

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
        assert_eq!(
            files_a, files_b,
            "part {p} file names must match across runs"
        );
        for name in files_a {
            let a = std::fs::read(dir_a.join(&name)).unwrap();
            let b = std::fs::read(dir_b.join(&name)).unwrap();
            assert_eq!(
                a, b,
                "part {p} file {name:?} must be byte-identical across runs"
            );
        }
    }
}

#[test]
fn tiled_sparse_diagonal_covered_once_across_parts() {
    // K larger than the number of band pairs => some parts own no band pairs
    // and write nothing; the diagonal must still be covered exactly once.
    let tmp = tempfile::tempdir().expect("tempdir");
    let n = 10usize;
    let dataset = build_dataset(tmp.path(), n, 40);
    let cutoff = 0.05;
    let band_size = 4; // 3 bands => 6 band pairs
    let out = tmp.path().join("tiled");
    let k = 6;
    for p in 1..=k {
        run_tiled_part(&dataset, &out, cutoff, band_size, (p, k));
    }
    let cells = read_tiled_cells(&out, "EUR");
    for i in 0..n as u32 {
        assert!(
            cells.contains_key(&(i, i)),
            "diagonal for sample {i} missing (gap in cover)"
        );
    }
}

#[test]
fn grm_part_sparse_rejects_non_parquet_format() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 8, 20);
    let mut cfg = base_cfg(&dataset, &tmp.path().join("out"), 0.05, 4);
    cfg.grm_part = Some((1, 2));
    let mut formats = BTreeSet::new();
    formats.insert(GrmOutputFormat::SaigeMtx);
    cfg.output_formats = formats;
    assert!(
        run_grm(cfg).is_err(),
        "grm_part sparse with a non-parquet format must be rejected"
    );
}
