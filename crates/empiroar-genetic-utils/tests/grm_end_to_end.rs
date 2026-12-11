//! End-to-end GRM over a small on-disk Roar dataset: exercises block planning,
//! the screen + refine passes, the dense path, and the output writers.

use std::collections::BTreeSet;
use std::sync::Arc;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{run_grm, GrmComputeMode, GrmConfig, GrmOutputFormat, GrmResult};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::variant_source::{
    InlineIds, ResolvedVariantList, SampleSetBinding, VariantSourceResolver,
};
use empiroar_storage::InMemoryStorageBackend;

/// `ids` as an inline `--variants` list.
fn variant_list(ids: &[String]) -> Arc<ResolvedVariantList> {
    VariantSourceResolver::new(Arc::new(InMemoryStorageBackend::new()))
        .resolve(
            &ids.join(","),
            &SampleSetBinding::Cohort,
            InlineIds::Accepted,
            "--variants",
        )
        .expect("inline ids resolve")
}

/// Build a dataset with an injected pair of near-duplicate samples so the GRM
/// has at least one strongly-related off-diagonal entry the screen will flag.
fn build_dataset(dir: &std::path::Path, n_samples: usize, n_variants: usize) -> String {
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i:04}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            for s in 0..n_samples {
                // Sample 1 is a near-clone of sample 0 (same genotype), so the
                // (1,0) relatedness is high. Others spread deterministically.
                let src = if s == 1 { 0 } else { s };
                match (src * 3 + v * 7) % 5 {
                    0 | 1 => {} // hom-ref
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
        .description("grm e2e fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

fn expect_sparse(result: GrmResult) -> empiroar_genetic_utils::SparseGrmResult {
    match result {
        GrmResult::Sparse(s) => s,
        other => panic!("expected sparse result, got {other:?}"),
    }
}

#[test]
fn screen_refine_runs_and_writes_all_sparse_formats() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 24, 80);
    let out = tmp.path().join("grm_out");

    let mut config = GrmConfig::with_required_paths(dataset, out.to_str().unwrap().to_string());
    config.block_size = 16;
    config.sample_set_id = "EUR".to_string();
    config.min_maf = 0.0; // keep all polymorphic markers in the tiny fixture
    config.relatedness_cutoff = Some(0.05);
    config.num_screen_markers = 80; // use all markers so the screen is exhaustive
    config.band_size = 8;
    let mut formats = BTreeSet::new();
    formats.insert(GrmOutputFormat::Parquet);
    formats.insert(GrmOutputFormat::SaigeMtx);
    formats.insert(GrmOutputFormat::GctaSp);
    config.output_formats = formats;

    let sparse = expect_sparse(run_grm(config).expect("run grm"));

    // Diagonal covers every sample.
    assert_eq!(sparse.diagonal.len(), 24);
    // The injected near-clone pair (1,0) must be retained.
    assert!(
        sparse
            .entries
            .iter()
            .any(|e| e.i == 1 && e.j == 0 && e.value >= 0.05),
        "near-clone pair (1,0) should be a retained relative"
    );

    // All three files exist.
    let grm_dir = out.join("grm");
    assert!(grm_dir
        .join("sample_set_id=EUR")
        .join("part-00000000.parquet")
        .exists());
    assert!(grm_dir.join("EUR.sparseGRM.mtx").exists());
    assert!(grm_dir.join("EUR.sparseGRM.mtx.sampleIDs.txt").exists());
    assert!(grm_dir.join("EUR.grm.sp").exists());
    assert!(grm_dir.join("EUR.grm.id").exists());

    // MatrixMarket header sanity.
    let mtx = std::fs::read_to_string(grm_dir.join("EUR.sparseGRM.mtx")).unwrap();
    assert!(mtx.starts_with("%%MatrixMarket matrix coordinate real symmetric\n"));
    // sampleIDs file: one id per line, matrix order.
    let ids = std::fs::read_to_string(grm_dir.join("EUR.sparseGRM.mtx.sampleIDs.txt")).unwrap();
    assert_eq!(ids.lines().count(), 24);
    assert_eq!(ids.lines().next().unwrap(), "S0000");
}

#[test]
fn screen_refine_agrees_with_dense_on_retained_pairs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 20, 60);

    let cutoff = 0.05;

    // Dense oracle.
    let mut dense_cfg = GrmConfig::with_required_paths(
        dataset.clone(),
        tmp.path().join("dense").to_str().unwrap().to_string(),
    );
    dense_cfg.block_size = 16;
    dense_cfg.min_maf = 0.0;
    dense_cfg.compute_mode = GrmComputeMode::Dense;
    dense_cfg.relatedness_cutoff = Some(cutoff);
    // Request gcta-bin so the run takes the whole-matrix path and returns the
    // in-memory dense matrix used here as the oracle (parquet-only dense now
    // takes the memory-bounded tiled path, which does not return the matrix).
    let mut dense_formats = BTreeSet::new();
    dense_formats.insert(GrmOutputFormat::GctaBin);
    dense_cfg.output_formats = dense_formats;
    let dense_result = run_grm(dense_cfg).expect("dense");
    let dense = match dense_result {
        GrmResult::Dense(d) => d,
        other => panic!("expected dense, got {other:?}"),
    };

    // Screen + refine using all markers (exhaustive screen).
    let mut sr_cfg = GrmConfig::with_required_paths(
        dataset,
        tmp.path().join("sr").to_str().unwrap().to_string(),
    );
    sr_cfg.block_size = 16;
    sr_cfg.min_maf = 0.0;
    sr_cfg.relatedness_cutoff = Some(cutoff);
    sr_cfg.num_screen_markers = 60;
    sr_cfg.band_size = 8;
    let sparse = expect_sparse(run_grm(sr_cfg).expect("screen-refine"));

    // Same marker count.
    assert_eq!(sparse.m_markers, dense.m_markers);

    // Diagonal agrees element-wise.
    for i in 0..sparse.diagonal.len() {
        assert!(
            (sparse.diagonal[i] - dense.gram[[i, i]]).abs() < 1e-9,
            "diagonal {i} mismatch: {} vs {}",
            sparse.diagonal[i],
            dense.gram[[i, i]]
        );
    }

    // Every screen+refine retained pair appears in the dense matrix with the
    // same value (value-parity on the intersection).
    for e in &sparse.entries {
        let dense_val = dense.gram[[e.i, e.j]];
        assert!(
            (e.value - dense_val).abs() < 1e-9,
            "pair ({},{}) value mismatch: {} vs {}",
            e.i,
            e.j,
            e.value,
            dense_val
        );
        assert!(dense_val >= cutoff, "retained pair below cutoff in dense");
    }
}

#[test]
fn dense_mode_writes_gcta_binary() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 12, 40);
    let out = tmp.path().join("dense_out");

    let mut config = GrmConfig::with_required_paths(dataset, out.to_str().unwrap().to_string());
    config.block_size = 16;
    config.sample_set_id = "ALL".to_string();
    config.min_maf = 0.0;
    config.compute_mode = GrmComputeMode::Dense;
    config.relatedness_cutoff = None; // full dense
    let mut formats = BTreeSet::new();
    formats.insert(GrmOutputFormat::GctaBin);
    config.output_formats = formats;

    let result = run_grm(config).expect("dense grm");
    match result {
        GrmResult::Dense(d) => assert_eq!(d.gram.dim(), (12, 12)),
        _ => panic!("expected dense"),
    }

    let grm_dir = out.join("grm");
    let bin = grm_dir.join("ALL.grm.bin");
    assert!(bin.exists());
    assert!(grm_dir.join("ALL.grm.N.bin").exists());
    assert!(grm_dir.join("ALL.grm.id").exists());
    // n(n+1)/2 * 4 bytes = 12*13/2*4 = 312.
    assert_eq!(std::fs::metadata(&bin).unwrap().len(), 312);
}

#[test]
fn gcta_bin_requires_dense_mode() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 12, 40);
    let mut config = GrmConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    config.block_size = 16;
    config.compute_mode = GrmComputeMode::ScreenRefine;
    let mut formats = BTreeSet::new();
    formats.insert(GrmOutputFormat::GctaBin);
    config.output_formats = formats;
    assert!(
        run_grm(config).is_err(),
        "gcta-bin without dense mode should error"
    );
}

/// Build a dataset with a chosen row-group size so a block size can be made to
/// cut row groups. All variants are polymorphic.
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
        .description("grm block-size regression fixture")
        .rows_per_batch(rows_per_batch)
        .batches_per_file(batches_per_file)
        .build()
        .expect("build dataset");
    path
}

/// A dense GRM restricted to `--variants` must be identical whatever
/// the `--block-size`. Row groups hold four variants; block size 2 cuts every
/// group, 3 cuts most, 4 aligns, 100 reads whole files. Before the fix, cutting
/// block sizes admitted unlisted variants and changed both the marker count and
/// the matrix.
#[test]
fn dense_grm_invariant_to_block_size_under_selection() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset_rows_per_batch(tmp.path(), 16, 24, 4);
    let selection: Vec<String> = [1000u32, 1002, 1005, 1010, 1017, 1022]
        .iter()
        .map(|p| format!("chr1:{p}:A:G"))
        .collect();

    let run_dense = |block_size: usize| -> empiroar_genetic_utils::DenseGrmResult {
        let mut config = GrmConfig::with_required_paths(
            dataset.clone(),
            tmp.path()
                .join(format!("grm_{block_size}"))
                .to_str()
                .unwrap()
                .to_string(),
        );
        config.block_size = block_size;
        config.min_maf = 0.0;
        config.compute_mode = GrmComputeMode::Dense;
        config.relatedness_cutoff = None;
        config.variant_list = Some(variant_list(&selection));
        let mut formats = BTreeSet::new();
        // gcta-bin forces the whole-matrix path, which returns the dense matrix.
        formats.insert(GrmOutputFormat::GctaBin);
        config.output_formats = formats;
        match run_grm(config).expect("dense grm") {
            GrmResult::Dense(d) => d,
            other => panic!("expected dense result, got {other:?}"),
        }
    };

    let reference = run_dense(100);
    assert_eq!(
        reference.m_markers,
        selection.len(),
        "all selected variants are polymorphic and must be used"
    );
    for block_size in [2usize, 3, 4] {
        let result = run_dense(block_size);
        assert_eq!(
            result.m_markers, reference.m_markers,
            "block_size={block_size}: marker count must match the whole-file run"
        );
        let (n, _) = reference.gram.dim();
        for i in 0..n {
            for j in 0..n {
                let a = reference.gram[[i, j]];
                let b = result.gram[[i, j]];
                assert!(
                    (a - b).abs() <= 1e-8 * a.abs().max(1.0),
                    "block_size={block_size}: GRM[{i},{j}] differs: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn sparse_format_without_cutoff_is_rejected_up_front() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 12, 40);
    let mut config = GrmConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    config.block_size = 16;
    config.compute_mode = GrmComputeMode::Dense;
    config.relatedness_cutoff = None; // --no-cutoff: no thresholded (sparse) result
    let mut formats = BTreeSet::new();
    formats.insert(GrmOutputFormat::Parquet);
    config.output_formats = formats;

    let err = run_grm(config).expect_err("sparse format without a cutoff should error");
    let msg = err.to_string();
    assert!(
        msg.contains("thresholded (sparse) result") && msg.contains("gcta-bin"),
        "expected a config-validation message pointing at gcta-bin, got: {msg}"
    );
}

#[test]
fn absent_target_chromosome_is_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 12, 40);
    let mut config = GrmConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    config.chromosomes = vec!["chr2".to_string()];
    let err = run_grm(config).expect_err("a chromosome absent from the dataset must error");
    assert!(
        err.to_string().contains(
            "--target-chromosomes: 'chr2' is not in the dataset. \
             Dataset chromosomes: chr1."
        ),
        "unexpected message: {err}"
    );
}
