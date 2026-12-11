//! End-to-end dense KING-robust over a small on-disk Roar dataset.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{run_king, KingConfig};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

/// Build a dataset with sample 1 a clone of sample 0; others spread like the
/// GRM fixture. Variant ids are `chr1:POS:A:G`.
fn build_dataset(dir: &std::path::Path, n_samples: usize, n_variants: usize) -> String {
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
        .description("king e2e fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

fn king_table_path(out: &std::path::Path, sample_set_id: &str) -> std::path::PathBuf {
    out.join("king")
        .join(format!("sample_set_id={sample_set_id}"))
        .join("part-00000000.parquet")
}

fn read_kept(path: &std::path::Path) -> Vec<bool> {
    use arrow::array::BooleanArray;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let file = std::fs::File::open(path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("reader builder")
        .build()
        .expect("reader");
    let mut kept = Vec::new();
    for batch in reader {
        let batch = batch.expect("batch");
        let col = batch
            .column_by_name("kept")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        for r in 0..batch.num_rows() {
            kept.push(col.value(r));
        }
    }
    kept
}

fn read_table_rows(path: &std::path::Path) -> Vec<(u32, u32, f64)> {
    use arrow::array::{Float64Array, UInt32Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let file = std::fs::File::open(path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("reader builder")
        .build()
        .expect("reader");
    let mut rows = Vec::new();
    for batch in reader {
        let batch = batch.expect("batch");
        let i = batch
            .column_by_name("i")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        let j = batch
            .column_by_name("j")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        let k = batch
            .column_by_name("kinship")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        for r in 0..batch.num_rows() {
            rows.push((i.value(r), j.value(r), k.value(r)));
        }
    }
    rows
}

#[test]
fn king_runs_end_to_end_and_writes_table() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 8, 40);
    let out = tmp.path().join("king_out");

    let mut config = KingConfig::with_required_paths(dataset, out.to_str().unwrap().to_string());
    config.block_size = 8;
    config.sample_set_id = "EUR".to_string();
    config.make_matrix = true;
    config.king_cutoff = Some(0.4);
    config.retain_rows = true;

    let result = run_king(config, None).expect("run king");

    assert_eq!(result.sample_ids.len(), 8);
    assert_eq!(result.rows.len(), 28);
    assert_eq!(result.n_variants_used, 40);

    let clone = result
        .rows
        .iter()
        .find(|r| r.i == 1 && r.j == 0)
        .expect("clone pair");
    assert!(
        (clone.counts.kinship() - 0.5).abs() < 0.05,
        "clone kinship {} not near 0.5",
        clone.counts.kinship()
    );

    let table = king_table_path(&out, "EUR");
    assert!(table.exists(), "missing output: {}", table.display());
    assert!(out
        .join("king_matrix")
        .join("sample_set_id=EUR")
        .join("part-00000000.parquet")
        .exists());
    assert!(out
        .join("king_cutoff")
        .join("sample_set_id=EUR")
        .join("part-00000000.parquet")
        .exists());
}

/// Build a dataset with a chosen row-group size so a block size can cut row
/// groups. All variants polymorphic; sample 1 clones sample 0.
fn build_dataset_rows_per_batch(
    dir: &std::path::Path,
    n_samples: usize,
    n_variants: usize,
    rows_per_batch: usize,
) -> String {
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i:04}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            for s in 0..n_samples {
                let src = if s == 1 { 0 } else { s };
                match (src * 3 + v * 7) % 5 {
                    0 | 1 => {}
                    2 | 3 => g.hets.add(s as u32),
                    _ => g.encoded_homs.add(s as u32),
                }
            }
            g
        })
        .collect();
    let roar_dir = dir.join("dataset.roar");
    let path = roar_dir.to_str().expect("roar path").to_string();
    let batches_per_file = n_variants.div_ceil(rows_per_batch).max(1);
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(&path)
        .description("king block-size regression fixture")
        .rows_per_batch(rows_per_batch)
        .batches_per_file(batches_per_file)
        .build()
        .expect("build dataset");
    path
}

/// KING restricted to `--variants` must use exactly the selected
/// variants and produce identical kinship whatever the `--block-size`. Row groups
/// hold four variants; block size 2 cuts every group, 3 cuts most, 4 aligns, 100
/// reads whole files. Before the fix, cutting block sizes inflated
/// `n_variants_used` with unlisted variants and changed the kinships.
#[test]
fn king_invariant_to_block_size_under_selection() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset_rows_per_batch(tmp.path(), 12, 24, 4);
    let selection: Vec<String> = [1000u32, 1002, 1005, 1010, 1017, 1022]
        .iter()
        .map(|p| format!("chr1:{p}:A:G"))
        .collect();

    let run = |block_size: usize| -> empiroar_genetic_utils::KingResult {
        let mut config = KingConfig::with_required_paths(
            dataset.clone(),
            tmp.path()
                .join(format!("king_{block_size}"))
                .to_str()
                .unwrap()
                .to_string(),
        );
        config.block_size = block_size;
        config.variants = Some(selection.clone());
        run_king(config, None).expect("run king")
    };

    let reference = run(100);
    assert_eq!(
        reference.n_variants_used,
        selection.len(),
        "all selected variants are polymorphic and must be used"
    );
    for block_size in [2usize, 3, 4] {
        let result = run(block_size);
        assert_eq!(
            result.n_variants_used, reference.n_variants_used,
            "block_size={block_size}: variant count must match the whole-file run"
        );
        assert_eq!(
            result.rows.len(),
            reference.rows.len(),
            "block_size={block_size}: pair count must match"
        );
        for (a, b) in result.rows.iter().zip(reference.rows.iter()) {
            assert_eq!(
                (a.i, a.j),
                (b.i, b.j),
                "block_size={block_size}: pair order"
            );
            let (ka, kb) = (a.counts.kinship(), b.counts.kinship());
            // Block-size invariance: values must agree. On this small selection
            // some pairs are degenerate (zero-denominator -> NaN, or -inf); those
            // are consistent across block sizes and not what this test guards
            // (that is `n_variants_used` above), so treat matching non-finite
            // values as equal.
            let agree = if ka.is_finite() && kb.is_finite() {
                (ka - kb).abs() <= 1e-9
            } else {
                ka.total_cmp(&kb).is_eq()
            };
            assert!(
                agree,
                "block_size={block_size}: kinship for pair ({},{}) differs: {ka} vs {kb}",
                a.i, a.j,
            );
        }
    }
}

#[test]
fn king_sample_subset_pushdown_yields_six_pairs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 8, 40);
    let out = tmp.path().join("subset");

    let mut config = KingConfig::with_required_paths(dataset, out.to_str().unwrap().to_string());
    config.block_size = 8;
    config.retain_rows = true;
    config.sample_ids = Some(vec![
        "S0000".to_string(),
        "S0001".to_string(),
        "S0002".to_string(),
        "S0003".to_string(),
    ]);

    let result = run_king(config, None).expect("run king");
    assert_eq!(result.sample_ids.len(), 4);
    assert_eq!(result.rows.len(), 6);
}

#[test]
fn king_table_filter_drops_low_kinship_rows() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 8, 40);
    let out = tmp.path().join("filtered");

    let mut config = KingConfig::with_required_paths(dataset, out.to_str().unwrap().to_string());
    config.block_size = 8;
    config.sample_set_id = "EUR".to_string();
    config.table_filter = Some(0.4);
    config.retain_rows = true;

    let result = run_king(config, None).expect("run king");
    // A finite floor uses the stripe engine. Retained rows must match the
    // pairs a full triangle would keep.
    let mut dense = KingConfig::with_required_paths(
        build_dataset(tmp.path(), 8, 40),
        tmp.path().join("dense").to_str().unwrap().to_string(),
    );
    dense.block_size = 8;
    dense.sample_set_id = "dense".to_string();
    dense.retain_rows = true;
    let dense = run_king(dense, None).expect("dense king");
    let expect: Vec<_> = dense
        .rows
        .iter()
        .filter(|r| r.counts.kinship() >= 0.4)
        .collect();
    assert_eq!(result.rows.len(), expect.len());
    for (got, exp) in result.rows.iter().zip(expect.iter()) {
        assert_eq!((got.i, got.j), (exp.i, exp.j));
        assert_eq!(got.counts, exp.counts);
    }

    let written = read_table_rows(&king_table_path(&out, "EUR"));
    assert!(!written.is_empty(), "filter 0.4 should keep the clone pair");
    for &(i, j, k) in &written {
        assert!(k >= 0.4, "written pair ({i},{j}) kinship {k} below filter");
    }
    assert!(
        written.iter().any(|&(i, j, _)| i == 1 && j == 0),
        "clone pair missing from filtered table"
    );
}

/// A cutoff must not collect table rows. The table streams as part files, and
/// `king_cutoff/` matches a triangle run that sees the same pairs.
#[test]
fn king_cutoff_streams_table_and_matches_triangle_prune() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 8, 40);

    let mut streamed = KingConfig::with_required_paths(
        dataset.clone(),
        tmp.path().join("streamed").to_str().unwrap().to_string(),
    );
    streamed.block_size = 8;
    streamed.sample_set_id = "EUR".to_string();
    streamed.table_filter = Some(0.1);
    streamed.king_cutoff = Some(0.05);
    streamed.pair_budget_mib = Some(256);
    let streamed_result = run_king(streamed, None).expect("streamed king");
    assert!(
        streamed_result.rows.is_empty(),
        "cutoff must not retain table rows, got {}",
        streamed_result.rows.len()
    );

    let mut above = KingConfig::with_required_paths(
        dataset.clone(),
        tmp.path().join("above").to_str().unwrap().to_string(),
    );
    above.block_size = 8;
    above.sample_set_id = "EUR".to_string();
    above.table_filter = Some(0.2);
    above.king_cutoff = Some(0.4);
    above.pair_budget_mib = Some(256);
    let above_result = run_king(above, None).expect("cutoff above filter");
    assert!(above_result.rows.is_empty());

    let mut dense = KingConfig::with_required_paths(
        dataset,
        tmp.path().join("dense").to_str().unwrap().to_string(),
    );
    dense.block_size = 8;
    dense.sample_set_id = "dense".to_string();
    dense.make_matrix = true;
    dense.king_cutoff = Some(0.05);
    dense.retain_rows = true;
    let dense = run_king(dense, None).expect("triangle king");

    let streamed_table = read_table_rows(&king_table_path(
        tmp.path().join("streamed").as_path(),
        "EUR",
    ));
    let expect_table: Vec<(u32, u32, f64)> = dense
        .rows
        .iter()
        .filter(|r| r.counts.kinship() >= 0.1)
        .map(|r| (r.i as u32, r.j as u32, r.counts.kinship()))
        .collect();
    assert_eq!(streamed_table.len(), expect_table.len());
    for (got, exp) in streamed_table.iter().zip(expect_table.iter()) {
        assert_eq!((got.0, got.1), (exp.0, exp.1));
        assert!((got.2 - exp.2).abs() < 1e-9 || got.2.total_cmp(&exp.2).is_eq());
    }

    let above_table = read_table_rows(&king_table_path(tmp.path().join("above").as_path(), "EUR"));
    assert!(above_table.iter().all(|(_, _, k)| *k >= 0.2));
    let expect_above: Vec<_> = dense
        .rows
        .iter()
        .filter(|r| r.counts.kinship() >= 0.2)
        .collect();
    assert_eq!(above_table.len(), expect_above.len());

    let cutoff_path = tmp
        .path()
        .join("streamed")
        .join("king_cutoff")
        .join("sample_set_id=EUR")
        .join("part-00000000.parquet");
    let dense_cutoff = tmp
        .path()
        .join("dense")
        .join("king_cutoff")
        .join("sample_set_id=dense")
        .join("part-00000000.parquet");
    assert_eq!(read_kept(&cutoff_path), read_kept(&dense_cutoff));

    let above_cutoff = tmp
        .path()
        .join("above")
        .join("king_cutoff")
        .join("sample_set_id=EUR")
        .join("part-00000000.parquet");
    assert_eq!(read_kept(&above_cutoff).len(), 8);
}

#[test]
fn king_exact_counts_on_two_sample_three_variant_roar() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sample_ids = vec!["S0".to_string(), "S1".to_string()];
    let v0 = ETXRoaringGenotype::new("chr1:1000:A:G".to_string());
    // both hom-ref: homhom
    let mut v1 = ETXRoaringGenotype::new("chr1:1001:A:G".to_string());
    v1.hets.add(0);
    v1.hets.add(1);
    let mut v2 = ETXRoaringGenotype::new("chr1:1002:A:G".to_string());
    v2.encoded_homs.add(1);

    let roar_dir = tmp.path().join("tiny.roar");
    let path = roar_dir.to_str().unwrap().to_string();
    ParquetGenotypeRepository::build_dataset(&[v0, v1, v2], sample_ids)
        .output_path(&path)
        .description("king exact-count fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");

    let out = tmp.path().join("exact");
    let mut config = KingConfig::with_required_paths(path, out.to_str().unwrap().to_string());
    config.block_size = 2;
    config.report_counts = true;
    config.retain_rows = true;

    let result = run_king(config, None).expect("run king");
    assert_eq!(result.rows.len(), 1);
    assert_eq!(result.n_variants_used, 3);
    let c = result.rows[0].counts;
    assert_eq!(c.homhom, 2);
    assert_eq!(c.ibs0, 1);
    assert_eq!(c.hethet, 1);
    assert_eq!(c.het1_hom2, 0);
    assert_eq!(c.het2_hom1, 0);
    assert_eq!(c.nsnp(), 3);
    let expected = 0.5 - (4.0 * 1.0) / (4.0 * 1.0);
    assert!((c.kinship() - expected).abs() < 1e-12);
}

#[test]
fn king_skips_sex_chromosomes() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sample_ids = vec!["S0".to_string(), "S1".to_string()];
    let mut auto = ETXRoaringGenotype::new("chr1:1000:A:G".to_string());
    auto.hets.add(0);
    auto.hets.add(1);
    let mut x = ETXRoaringGenotype::new("chrX:1000:A:G".to_string());
    x.encoded_homs.add(1);

    let roar_dir = tmp.path().join("sex.roar");
    let path = roar_dir.to_str().unwrap().to_string();
    ParquetGenotypeRepository::build_dataset(&[auto, x], sample_ids)
        .output_path(&path)
        .description("king sex-chrom skip fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");

    let out = tmp.path().join("sex");
    let mut config = KingConfig::with_required_paths(path, out.to_str().unwrap().to_string());
    config.report_counts = true;
    config.retain_rows = true;
    let result = run_king(config, None).expect("run king");
    assert_eq!(result.n_variants_used, 1);
    let c = result.rows[0].counts;
    assert_eq!(c.hethet, 1);
    assert_eq!(c.ibs0, 0);
    assert_eq!(c.homhom, 0);
    assert_eq!(c.kinship(), 0.5);
}

#[test]
fn absent_target_chromosome_is_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 8, 40);
    let mut config = KingConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    config.chromosomes = vec!["chr2".to_string()];
    let err = run_king(config, None).expect_err("a chromosome absent from the dataset must error");
    assert!(
        err.to_string().contains(
            "--target-chromosomes: 'chr2' is not in the dataset. \
             Dataset chromosomes: chr1."
        ),
        "unexpected message: {err}"
    );
}
