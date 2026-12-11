//! End-to-end PCA over a small on-disk Roar dataset: exercises block planning,
//! the streaming Gram pass, the solver, loadings (Pass B), and partitioned
//! parquet output.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{run_pca, PcaConfig, PcaSolverKind, ScoreScaling};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

/// Build a tiny dataset: `n_samples` samples, `n_variants` variants, with a
/// deterministic pseudo-random genotype pattern that keeps every variant
/// polymorphic.
fn build_dataset(dir: &std::path::Path, n_samples: usize, n_variants: usize) -> String {
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i:04}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            for s in 0..n_samples {
                // Deterministic spread of 0/1/2 across samples.
                match (s * 3 + v * 7) % 5 {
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
        .description("pca e2e fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

#[test]
fn pca_runs_end_to_end_and_writes_partitions() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let n_samples = 20;
    let n_variants = 40;
    let dataset = build_dataset(tmp.path(), n_samples, n_variants);
    let out = tmp.path().join("pca_out");

    let mut config = PcaConfig::with_required_paths(dataset, out.to_str().unwrap().to_string());
    config.k = 5;
    config.block_size = 8;
    config.compute_loadings = true;
    config.sample_set_id = "EUR".to_string();

    let result = run_pca(config).expect("run pca");

    // Shapes.
    assert_eq!(result.eigenvalues.len(), 5);
    assert_eq!(result.scores.dim(), (n_samples, 5));
    let loadings = result.loadings.as_ref().expect("loadings present");
    assert_eq!(loadings.ncols(), 5);
    assert_eq!(loadings.nrows(), result.n_variants_used);
    assert_eq!(
        result.variant_ids.as_ref().map(|v| v.len()),
        Some(result.n_variants_used)
    );
    // Reference AF is row-aligned with the loadings and strictly polymorphic.
    let af = result.loadings_af.as_ref().expect("loadings af present");
    assert_eq!(af.len(), result.n_variants_used);
    for &p in af {
        assert!(p > 0.0 && p < 1.0, "reference af out of (0,1): {p}");
    }
    assert_eq!(result.sample_ids.len(), n_samples);

    // Eigenvalues descending and non-negative.
    for j in 1..result.eigenvalues.len() {
        assert!(result.eigenvalues[j - 1] >= result.eigenvalues[j] - 1e-9);
        assert!(result.eigenvalues[j] >= -1e-9);
    }

    // Partitioned output exists for each kind.
    for kind in ["scores", "eigenvalues", "loadings"] {
        let part = out
            .join(kind)
            .join("sample_set_id=EUR")
            .join("part-00000000.parquet");
        assert!(part.exists(), "missing output: {}", part.display());
    }
}

#[test]
fn scaled_scores_equal_raw_eigenvectors_times_singular_values() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 16, 30);

    let mut scaled_cfg = PcaConfig::with_required_paths(
        dataset.clone(),
        tmp.path().join("scaled").to_str().unwrap().to_string(),
    );
    scaled_cfg.k = 4;
    scaled_cfg.block_size = 8;
    scaled_cfg.score_scaling = ScoreScaling::Scaled;
    let scaled = run_pca(scaled_cfg).expect("scaled");

    let mut raw_cfg = PcaConfig::with_required_paths(
        dataset,
        tmp.path().join("raw").to_str().unwrap().to_string(),
    );
    raw_cfg.k = 4;
    raw_cfg.block_size = 8;
    raw_cfg.score_scaling = ScoreScaling::RawEigenvectors;
    let raw = run_pca(raw_cfg).expect("raw");

    // scaled[:, j] == raw[:, j] * sqrt(eigenvalue_j)
    for j in 0..4 {
        let s = scaled.eigenvalues[j].max(0.0).sqrt();
        for i in 0..scaled.scores.nrows() {
            let expected = raw.scores[[i, j]] * s;
            assert!(
                (scaled.scores[[i, j]] - expected).abs() < 1e-6,
                "PC{j} sample{i}: scaled={} raw*s={expected}",
                scaled.scores[[i, j]]
            );
        }
    }
}

#[test]
fn exact_and_randomized_agree_end_to_end() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 24, 60);

    let mut exact_cfg = PcaConfig::with_required_paths(
        dataset.clone(),
        tmp.path().join("exact").to_str().unwrap().to_string(),
    );
    exact_cfg.k = 4;
    exact_cfg.block_size = 16;
    exact_cfg.solver = PcaSolverKind::Exact;
    let exact = run_pca(exact_cfg).expect("exact");

    let mut rand_cfg = PcaConfig::with_required_paths(
        dataset,
        tmp.path().join("rand").to_str().unwrap().to_string(),
    );
    rand_cfg.k = 4;
    rand_cfg.block_size = 16;
    rand_cfg.solver = PcaSolverKind::Randomized;
    rand_cfg.oversampling = 20;
    rand_cfg.q_iterations = Some(5);
    let rand = run_pca(rand_cfg).expect("randomized");

    for j in 0..4 {
        let denom = exact.eigenvalues[j].abs().max(1e-9);
        let rel = (exact.eigenvalues[j] - rand.eigenvalues[j]).abs() / denom;
        assert!(rel < 1e-2, "PC{j}: rel diff {rel} too large");
    }
}

/// |Pearson| between two score columns (scale/sign invariant).
fn abscorr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for i in 0..a.len() {
        let da = a[i] - ma;
        let db = b[i] - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    if va == 0.0 || vb == 0.0 {
        return 0.0;
    }
    (cov / (va.sqrt() * vb.sqrt())).abs()
}

#[test]
fn streaming_matches_exact_on_leading_pcs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 24, 60);

    let mut exact_cfg = PcaConfig::with_required_paths(
        dataset.clone(),
        tmp.path().join("exact").to_str().unwrap().to_string(),
    );
    exact_cfg.k = 4;
    exact_cfg.block_size = 16;
    exact_cfg.solver = PcaSolverKind::Exact;
    let exact = run_pca(exact_cfg).expect("exact");

    // Gram-free streaming randomized, forced on (small n wouldn't auto-trigger).
    let mut stream_cfg = PcaConfig::with_required_paths(
        dataset,
        tmp.path().join("stream").to_str().unwrap().to_string(),
    );
    stream_cfg.k = 4;
    stream_cfg.block_size = 16;
    stream_cfg.solver = PcaSolverKind::Randomized;
    stream_cfg.gram_free = Some(true);
    stream_cfg.oversampling = 20;
    stream_cfg.q_iterations = Some(8);
    let stream = run_pca(stream_cfg).expect("streaming");

    assert_eq!(stream.scores.dim(), exact.scores.dim());
    assert_eq!(stream.n_variants_used, exact.n_variants_used);

    // Leading PCs (separated) must match exact closely.
    for j in 0..2 {
        let denom = exact.eigenvalues[j].abs().max(1e-9);
        let rel = (exact.eigenvalues[j] - stream.eigenvalues[j]).abs() / denom;
        assert!(rel < 1e-2, "PC{j} eigenvalue rel diff {rel} too large");
        let ec: Vec<f64> = exact.scores.column(j).to_vec();
        let sc: Vec<f64> = stream.scores.column(j).to_vec();
        let c = abscorr(&ec, &sc);
        assert!(
            c > 0.99,
            "PC{j} |corr| {c} between exact and streaming too low"
        );
    }
}

#[test]
fn streaming_engine_default_power_iterations_agree_with_exact() {
    // The streaming engine resolves `q_iterations = None` to its low engine
    // default (STREAMING_POWER_ITERATIONS). With generous oversampling the
    // leading, separated PCs must still track the exact solver.
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 24, 60);

    let mut exact_cfg = PcaConfig::with_required_paths(
        dataset.clone(),
        tmp.path().join("exact").to_str().unwrap().to_string(),
    );
    exact_cfg.k = 4;
    exact_cfg.block_size = 16;
    exact_cfg.solver = PcaSolverKind::Exact;
    let exact = run_pca(exact_cfg).expect("exact");

    let mut stream_cfg = PcaConfig::with_required_paths(
        dataset,
        tmp.path().join("stream").to_str().unwrap().to_string(),
    );
    stream_cfg.k = 4;
    stream_cfg.block_size = 16;
    stream_cfg.solver = PcaSolverKind::Randomized;
    stream_cfg.gram_free = Some(true);
    stream_cfg.oversampling = 20;
    // q_iterations left as None -> engine-aware streaming default.
    assert!(stream_cfg.q_iterations.is_none());
    let stream = run_pca(stream_cfg).expect("streaming");

    for j in 0..2 {
        let ec: Vec<f64> = exact.scores.column(j).to_vec();
        let sc: Vec<f64> = stream.scores.column(j).to_vec();
        let c = abscorr(&ec, &sc);
        assert!(
            c > 0.99,
            "PC{j} |corr| {c} between exact and streaming (engine-default q) too low"
        );
    }
}

#[test]
fn streaming_parallel_matches_serial_and_is_deterministic() {
    // Small blocks -> many block ranges, so num_threads>1 actually splits work.
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 24, 120);

    let make_cfg = |name: &str, threads: usize| {
        let mut cfg = PcaConfig::with_required_paths(
            dataset.clone(),
            tmp.path().join(name).to_str().unwrap().to_string(),
        );
        cfg.k = 4;
        cfg.block_size = 8; // ~15 blocks
        cfg.solver = PcaSolverKind::Randomized;
        cfg.gram_free = Some(true);
        cfg.oversampling = 20;
        cfg.q_iterations = Some(5);
        cfg.random_seed = 7;
        cfg.num_threads = Some(threads);
        cfg
    };

    let serial = run_pca(make_cfg("serial", 1)).expect("serial");
    let parallel = run_pca(make_cfg("parallel", 4)).expect("parallel");

    // Deterministic contiguous ranges + ordered reduction: the parallel result
    // matches the serial one on the leading, separated PCs to tight tolerance.
    for j in 0..2 {
        let denom = serial.eigenvalues[j].abs().max(1e-9);
        let rel = (serial.eigenvalues[j] - parallel.eigenvalues[j]).abs() / denom;
        assert!(
            rel < 1e-6,
            "PC{j} eigenvalue serial-vs-parallel rel diff {rel} too large"
        );
        let sc: Vec<f64> = serial.scores.column(j).to_vec();
        let pc: Vec<f64> = parallel.scores.column(j).to_vec();
        let c = abscorr(&sc, &pc);
        assert!(c > 0.999999, "PC{j} |corr| {c} serial-vs-parallel too low");
    }

    // Run-to-run determinism at fixed thread count: identical inputs, identical
    // range assignment and reduction order -> bitwise-identical eigenvalues.
    let parallel_again = run_pca(make_cfg("parallel_again", 4)).expect("parallel_again");
    assert_eq!(
        parallel.eigenvalues.to_vec(),
        parallel_again.eigenvalues.to_vec(),
        "streaming eigenvalues must be reproducible run-to-run at fixed threads"
    );
    assert_eq!(
        parallel.scores.as_slice().map(|s| s.to_vec()),
        parallel_again.scores.as_slice().map(|s| s.to_vec()),
        "streaming scores must be reproducible run-to-run at fixed threads"
    );
}

#[test]
fn streaming_rejects_per_pair_missingness() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 16, 30);
    let mut cfg = PcaConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    cfg.solver = PcaSolverKind::Randomized;
    cfg.gram_free = Some(true);
    cfg.missingness_mode = empiroar_genetic_utils::MissingnessMode::PerPair;
    assert!(run_pca(cfg).is_err(), "per-pair + gram-free should error");
}

#[test]
fn loadings_with_per_pair_missingness_is_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 16, 30);
    let mut cfg = PcaConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    cfg.k = 4;
    cfg.block_size = 8;
    cfg.compute_loadings = true;
    cfg.missingness_mode = empiroar_genetic_utils::MissingnessMode::PerPair;
    // Per-pair Gram + mean-impute loadings would be inconsistent → reject.
    assert!(run_pca(cfg).is_err(), "loadings + per-pair should error");
}

#[test]
fn block_size_zero_is_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 16, 30);
    let mut cfg = PcaConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    cfg.block_size = 0;
    assert!(run_pca(cfg).is_err(), "block_size 0 should error, not hang");
}

#[test]
fn k_greater_than_n_samples_is_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 8, 30);
    let mut cfg = PcaConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    cfg.k = 20; // > 8 samples
    cfg.block_size = 8;
    assert!(run_pca(cfg).is_err(), "k > n_samples should error");
}

#[test]
fn auto_stream_with_exact_solver_succeeds_via_randomized() {
    // Auto-streaming triggers (tiny --max-gram-gb) while the default solver is
    // exact. Previously this silently ran streaming randomized under solver=
    // exact; it must now still succeed (warn + stream), not error or hang.
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 24, 60);
    let mut cfg = PcaConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    cfg.k = 3;
    cfg.block_size = 16;
    cfg.solver = PcaSolverKind::Exact; // default
    cfg.gram_free = None; // auto
    cfg.max_gram_gb = 1e-12; // force auto-stream even at tiny n
    let result = run_pca(cfg).expect("auto-stream + exact should succeed via randomized");
    assert_eq!(result.scores.ncols(), 3);
}

#[test]
fn explicit_gram_free_with_exact_solver_is_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 16, 30);
    let mut cfg = PcaConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    cfg.solver = PcaSolverKind::Exact;
    cfg.gram_free = Some(true); // explicit contradiction
    assert!(
        run_pca(cfg).is_err(),
        "explicit --gram-free + exact should error"
    );
}

#[test]
fn absent_target_chromosome_is_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dataset = build_dataset(tmp.path(), 12, 30);
    let mut cfg = PcaConfig::with_required_paths(
        dataset,
        tmp.path().join("out").to_str().unwrap().to_string(),
    );
    cfg.k = 2;
    cfg.chromosomes = vec!["chr2".to_string()];
    let err = run_pca(cfg).expect_err("a chromosome absent from the dataset must error");
    assert!(
        err.to_string().contains(
            "--target-chromosomes: 'chr2' is not in the dataset. \
             Dataset chromosomes: chr1."
        ),
        "unexpected message: {err}"
    );
}
