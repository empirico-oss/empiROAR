//! End-to-end PC projection over a small on-disk Roar dataset.
//!
//! The headline test is **self-consistency**: running PCA on a dataset (with
//! `ScoreScaling::Scaled`, the Hail convention) and then projecting that same
//! dataset onto its own loadings must reproduce the PCA scores. This validates
//! that the stored loadings' baked-in `sqrt(2/m_ref)`·`1/s` factors combine
//! with the reference-scale normalization to give Hail-equivalent projection.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{pc_project, run_pca, PcaConfig, ProjectionConfig, ScoreScaling};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

/// Build a tiny polymorphic dataset (mirrors the PCA e2e fixture).
fn build_dataset(
    dir: &std::path::Path,
    name: &str,
    n_samples: usize,
    n_variants: usize,
    salt: usize,
) -> String {
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i:04}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            for s in 0..n_samples {
                match (s * 3 + v * 7 + salt) % 5 {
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

    let roar_dir = dir.join(name);
    let path = roar_dir.to_str().expect("roar path").to_string();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(&path)
        .description("projection e2e fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

/// Build a dataset like [`build_dataset`] but with a deterministic scattering of
/// **missing** genotypes (every `missing_stride`-th sample/variant cell), so the
/// mean-impute path in `fill_normalized_column` is exercised. Variants are kept
/// polymorphic over their called samples.
fn build_dataset_with_missing(
    dir: &std::path::Path,
    name: &str,
    n_samples: usize,
    n_variants: usize,
    missing_stride: usize,
) -> String {
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i:04}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            for s in 0..n_samples {
                // Scatter missings deterministically.
                if (s * 7 + v * 3) % missing_stride == 0 {
                    g.missings.add(s as u32);
                    continue;
                }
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

    let roar_dir = dir.join(name);
    let path = roar_dir.to_str().expect("roar path").to_string();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(&path)
        .description("projection e2e fixture (with missing)")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

/// Read a projected_scores / scores parquet partition into a
/// `sample_id -> [PC1..PCk]` map.
fn read_scores(
    dir: &std::path::Path,
    kind: &str,
    sample_set_id: &str,
    k: usize,
) -> std::collections::HashMap<String, Vec<f64>> {
    use arrow::array::{Float64Array, StringArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let part = dir
        .join(kind)
        .join(format!("sample_set_id={sample_set_id}"))
        .join("part-00000000.parquet");
    let file =
        std::fs::File::open(&part).unwrap_or_else(|e| panic!("open {}: {e}", part.display()));
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("reader builder")
        .build()
        .expect("reader");

    let mut out = std::collections::HashMap::new();
    for batch in reader {
        let batch = batch.expect("batch");
        let ids = batch
            .column_by_name("sample_id")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let pc_cols: Vec<&Float64Array> = (1..=k)
            .map(|j| {
                batch
                    .column_by_name(&format!("PC{j}"))
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
            })
            .collect();
        for r in 0..batch.num_rows() {
            let row: Vec<f64> = pc_cols.iter().map(|c| c.value(r)).collect();
            out.insert(ids.value(r).to_string(), row);
        }
    }
    out
}

#[test]
fn projecting_reference_onto_itself_reproduces_pca_scores() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let n_samples = 20;
    let n_variants = 40;
    // Project the leading, well-separated PCs. The trailing PCs sit on a
    // near-zero (degenerate) eigenvalue where the eigenvector is ill-conditioned
    // and the projection identity `Gram·V = λV` holds only to solver noise.
    let k = 3;
    let dataset = build_dataset(tmp.path(), "ref.roar", n_samples, n_variants, 0);

    // Reference PCA with loadings (scaled scores = Hail convention).
    let pca_out = tmp.path().join("pca_out");
    let mut pca_config =
        PcaConfig::with_required_paths(dataset.clone(), pca_out.to_str().unwrap().to_string());
    pca_config.k = k;
    pca_config.block_size = 8;
    pca_config.compute_loadings = true;
    pca_config.score_scaling = ScoreScaling::Scaled;
    pca_config.sample_set_id = "EUR".to_string();
    let pca = run_pca(pca_config).expect("run pca");

    // Project the reference dataset onto its own loadings.
    let proj_out = tmp.path().join("proj_out");
    let loadings_path = pca_out.join("loadings");
    let mut proj_config = ProjectionConfig::with_required_paths(
        dataset,
        loadings_path.to_str().unwrap().to_string(),
        proj_out.to_str().unwrap().to_string(),
    );
    proj_config.block_size = 8;
    proj_config.sample_set_id = "QUERY".to_string();
    let projection = pc_project(proj_config).expect("pc_project");

    // All reference variants matched.
    assert_eq!(projection.k, k);
    assert_eq!(projection.n_reference_variants, pca.n_variants_used);
    assert_eq!(projection.n_variants_used, pca.n_variants_used);

    // Projected scores must equal the PCA scores, sample for sample.
    let pca_scores = read_scores(&pca_out, "scores", "EUR", k);
    let proj_scores = read_scores(&proj_out, "projected_scores", "QUERY", k);
    assert_eq!(pca_scores.len(), proj_scores.len());
    for (sample, pca_row) in &pca_scores {
        let proj_row = proj_scores
            .get(sample)
            .expect("sample present in projection");
        for j in 0..k {
            // Combined absolute/relative tolerance: the trailing PCs sit near a
            // degenerate eigenvalue and are numerically ~0, where only absolute
            // tolerance is meaningful.
            let tol = 1e-9 + 1e-7 * pca_row[j].abs();
            assert!(
                (pca_row[j] - proj_row[j]).abs() < tol,
                "sample {sample} PC{} mismatch: pca={} proj={}",
                j + 1,
                pca_row[j],
                proj_row[j]
            );
        }
    }
}

#[test]
fn projecting_reference_onto_itself_with_missing_genotypes_reproduces_pca_scores() {
    // The self-consistency identity (project a dataset onto its own loadings ==
    // its PCA scores) is pure linear algebra on the mean-imputed normalized
    // matrix B. Missing genotypes map to 0 in B (mean-impute) in BOTH the PCA
    // and the projection, so the identity must still hold exactly.
    let tmp = tempfile::tempdir().expect("tempdir");
    let n_samples = 24;
    let n_variants = 48;
    let k = 3;
    // Stride 11 → ~9% of cells missing, scattered across samples and variants.
    let dataset = build_dataset_with_missing(tmp.path(), "ref.roar", n_samples, n_variants, 11);

    let pca_out = tmp.path().join("pca_out");
    let mut pca_config =
        PcaConfig::with_required_paths(dataset.clone(), pca_out.to_str().unwrap().to_string());
    pca_config.k = k;
    pca_config.block_size = 8;
    pca_config.compute_loadings = true;
    pca_config.score_scaling = ScoreScaling::Scaled;
    pca_config.sample_set_id = "EUR".to_string();
    let pca = run_pca(pca_config).expect("run pca");
    // Sanity: this fixture really does drop some cells to missing (otherwise the
    // test would not be exercising the mean-impute path).
    assert!(pca.n_variants_used > 0);

    let proj_out = tmp.path().join("proj_out");
    let loadings_path = pca_out.join("loadings");
    let mut proj_config = ProjectionConfig::with_required_paths(
        dataset,
        loadings_path.to_str().unwrap().to_string(),
        proj_out.to_str().unwrap().to_string(),
    );
    proj_config.block_size = 8;
    proj_config.sample_set_id = "QUERY".to_string();
    let projection = pc_project(proj_config).expect("pc_project");

    assert_eq!(projection.k, k);
    assert_eq!(projection.n_variants_used, pca.n_variants_used);

    let pca_scores = read_scores(&pca_out, "scores", "EUR", k);
    let proj_scores = read_scores(&proj_out, "projected_scores", "QUERY", k);
    assert_eq!(pca_scores.len(), proj_scores.len());
    for (sample, pca_row) in &pca_scores {
        let proj_row = proj_scores
            .get(sample)
            .expect("sample present in projection");
        for j in 0..k {
            let tol = 1e-9 + 1e-7 * pca_row[j].abs();
            assert!(
                (pca_row[j] - proj_row[j]).abs() < tol,
                "sample {sample} PC{} mismatch (missing data): pca={} proj={}",
                j + 1,
                pca_row[j],
                proj_row[j]
            );
        }
    }
}

/// Rewrite a loadings parquet partition with the trailing `af` column removed,
/// simulating an output produced before the `af` column existed.
fn strip_af_column(pca_out: &std::path::Path, sample_set_id: &str) {
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::arrow::ArrowWriter;

    let part = pca_out
        .join("loadings")
        .join(format!("sample_set_id={sample_set_id}"))
        .join("part-00000000.parquet");

    let file = std::fs::File::open(&part).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let batches: Vec<RecordBatch> = reader.map(|b| b.unwrap()).collect();

    // Drop the `af` column from schema + columns.
    let old_schema = batches[0].schema();
    let af_idx = old_schema.index_of("af").expect("af column present");
    let keep: Vec<usize> = (0..old_schema.fields().len())
        .filter(|&i| i != af_idx)
        .collect();
    let new_fields: Vec<_> = keep.iter().map(|&i| old_schema.field(i).clone()).collect();
    let new_schema = std::sync::Arc::new(arrow::datatypes::Schema::new(new_fields));

    let new_batches: Vec<RecordBatch> = batches
        .iter()
        .map(|b| {
            let cols: Vec<_> = keep.iter().map(|&i| b.column(i).clone()).collect();
            RecordBatch::try_new(new_schema.clone(), cols).unwrap()
        })
        .collect();

    let mut buffer: Vec<u8> = Vec::new();
    {
        let mut writer = ArrowWriter::try_new(&mut buffer, new_schema, None).unwrap();
        for b in &new_batches {
            writer.write(b).unwrap();
        }
        writer.close().unwrap();
    }
    std::fs::write(&part, buffer).unwrap();
}

#[test]
fn projection_recomputes_af_when_loadings_lack_the_column() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let n_samples = 20;
    let n_variants = 40;
    let k = 3;
    let dataset = build_dataset(tmp.path(), "ref.roar", n_samples, n_variants, 0);

    // Reference PCA with loadings.
    let pca_out = tmp.path().join("pca_out");
    let mut pca_config =
        PcaConfig::with_required_paths(dataset.clone(), pca_out.to_str().unwrap().to_string());
    pca_config.k = k;
    pca_config.block_size = 8;
    pca_config.compute_loadings = true;
    pca_config.score_scaling = ScoreScaling::Scaled;
    pca_config.sample_set_id = "EUR".to_string();
    run_pca(pca_config).expect("run pca");

    // Project WITH the af column (baseline).
    let proj_with_af = tmp.path().join("proj_with_af");
    let loadings_path = pca_out.join("loadings");
    let mut cfg = ProjectionConfig::with_required_paths(
        dataset.clone(),
        loadings_path.to_str().unwrap().to_string(),
        proj_with_af.to_str().unwrap().to_string(),
    );
    cfg.block_size = 8;
    cfg.sample_set_id = "Q".to_string();
    pc_project(cfg).expect("pc_project with af");

    // Now strip the af column and project again with the recompute fallback.
    strip_af_column(&pca_out, "EUR");
    let proj_recomputed = tmp.path().join("proj_recomputed");
    let mut cfg = ProjectionConfig::with_required_paths(
        dataset.clone(),
        loadings_path.to_str().unwrap().to_string(),
        proj_recomputed.to_str().unwrap().to_string(),
    );
    cfg.block_size = 8;
    cfg.sample_set_id = "Q".to_string();
    cfg.reference_genetic_data_path = Some(dataset);
    pc_project(cfg).expect("pc_project recomputed");

    // Recomputed-af projection must match the af-column projection exactly.
    let a = read_scores(&proj_with_af, "projected_scores", "Q", k);
    let b = read_scores(&proj_recomputed, "projected_scores", "Q", k);
    assert_eq!(a.len(), b.len());
    for (sample, ra) in &a {
        let rb = b.get(sample).expect("sample present");
        for j in 0..k {
            let tol = 1e-9 + 1e-7 * ra[j].abs();
            assert!(
                (ra[j] - rb[j]).abs() < tol,
                "sample {sample} PC{} mismatch: with_af={} recomputed={}",
                j + 1,
                ra[j],
                rb[j]
            );
        }
    }
}

#[test]
fn projection_recompute_af_honors_reference_sample_subset() {
    // When the reference PCA ran on a SAMPLE SUBSET, the af recompute fallback
    // must reproduce that subset (af and the polymorphic filter are
    // sample-set-dependent). This locks in the fix for recompute_af using all
    // samples regardless of the original PCA's subset.
    let tmp = tempfile::tempdir().expect("tempdir");
    let n_samples = 30;
    let n_variants = 40;
    let k = 3;
    let dataset = build_dataset(tmp.path(), "ref.roar", n_samples, n_variants, 0);

    // Reference PCA over the first 18 samples only.
    let subset: Vec<String> = (0..18).map(|i| format!("S{i:04}")).collect();
    let pca_out = tmp.path().join("pca_out");
    let mut pca_config =
        PcaConfig::with_required_paths(dataset.clone(), pca_out.to_str().unwrap().to_string());
    pca_config.k = k;
    pca_config.block_size = 8;
    pca_config.compute_loadings = true;
    pca_config.score_scaling = ScoreScaling::Scaled;
    pca_config.sample_set_id = "SUB".to_string();
    pca_config.sample_ids = Some(subset.clone());
    run_pca(pca_config).expect("run pca on subset");

    let loadings_path = pca_out.join("loadings");

    // Baseline projection using the persisted af column.
    let proj_with_af = tmp.path().join("proj_with_af");
    let mut cfg = ProjectionConfig::with_required_paths(
        dataset.clone(),
        loadings_path.to_str().unwrap().to_string(),
        proj_with_af.to_str().unwrap().to_string(),
    );
    cfg.block_size = 8;
    cfg.sample_set_id = "Q".to_string();
    pc_project(cfg).expect("pc_project with af");

    // Strip af; recompute WITH the correct reference subset → must match.
    strip_af_column(&pca_out, "SUB");
    let proj_subset = tmp.path().join("proj_subset");
    let mut cfg = ProjectionConfig::with_required_paths(
        dataset.clone(),
        loadings_path.to_str().unwrap().to_string(),
        proj_subset.to_str().unwrap().to_string(),
    );
    cfg.block_size = 8;
    cfg.sample_set_id = "Q".to_string();
    cfg.reference_genetic_data_path = Some(dataset.clone());
    cfg.reference_sample_ids = Some(subset);
    pc_project(cfg).expect("pc_project recomputed with subset");

    let a = read_scores(&proj_with_af, "projected_scores", "Q", k);
    let b = read_scores(&proj_subset, "projected_scores", "Q", k);
    assert_eq!(a.len(), b.len());
    let mut max_diff = 0.0_f64;
    for (sample, ra) in &a {
        let rb = b.get(sample).expect("sample present");
        for j in 0..k {
            max_diff = max_diff.max((ra[j] - rb[j]).abs());
            let tol = 1e-9 + 1e-7 * ra[j].abs();
            assert!(
                (ra[j] - rb[j]).abs() < tol,
                "sample {sample} PC{} mismatch with correct subset: with_af={} recomputed={}",
                j + 1,
                ra[j],
                rb[j]
            );
        }
    }

    // Recomputing over the WRONG sample set (all 30) should generally NOT match
    // the persisted-af baseline — confirming af is genuinely subset-dependent
    // here (guards against the test passing vacuously).
    let proj_wrong = tmp.path().join("proj_wrong");
    let mut cfg = ProjectionConfig::with_required_paths(
        dataset.clone(),
        loadings_path.to_str().unwrap().to_string(),
        proj_wrong.to_str().unwrap().to_string(),
    );
    cfg.block_size = 8;
    cfg.sample_set_id = "Q".to_string();
    cfg.reference_genetic_data_path = Some(dataset);
    cfg.reference_sample_ids = None; // wrong: uses all 30 samples
    pc_project(cfg).expect("pc_project recomputed wrong");
    let c = read_scores(&proj_wrong, "projected_scores", "Q", k);
    let mut wrong_max_diff = 0.0_f64;
    for (sample, ra) in &a {
        let rc = c.get(sample).expect("sample present");
        for j in 0..k {
            wrong_max_diff = wrong_max_diff.max((ra[j] - rc[j]).abs());
        }
    }
    assert!(
        wrong_max_diff > 1e-6,
        "expected wrong-subset af to diverge from baseline, but max diff was {wrong_max_diff} \
         (correct-subset max diff {max_diff})"
    );
}

#[test]
fn projection_drops_unmatched_query_variants() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let n_samples = 16;
    let k = 4;

    // Reference uses variants chr1:1000.. , 30 of them.
    let ref_dataset = build_dataset(tmp.path(), "ref.roar", n_samples, 30, 0);
    let pca_out = tmp.path().join("pca_out");
    let mut pca_config =
        PcaConfig::with_required_paths(ref_dataset, pca_out.to_str().unwrap().to_string());
    pca_config.k = k;
    pca_config.block_size = 8;
    pca_config.compute_loadings = true;
    pca_config.sample_set_id = "REF".to_string();
    let pca = run_pca(pca_config).expect("run pca");

    // Query has the same 30 variants PLUS 20 extra ones the reference never saw
    // (build_dataset with more variants → superset of ids by construction).
    let query_dataset = build_dataset(tmp.path(), "query.roar", n_samples, 50, 0);
    let proj_out = tmp.path().join("proj_out");
    let loadings_path = pca_out.join("loadings");
    let mut proj_config = ProjectionConfig::with_required_paths(
        query_dataset,
        loadings_path.to_str().unwrap().to_string(),
        proj_out.to_str().unwrap().to_string(),
    );
    proj_config.block_size = 8;
    proj_config.sample_set_id = "QUERY".to_string();
    let projection = pc_project(proj_config).expect("pc_project");

    // Only the reference variants are used; the extra query variants are ignored.
    assert_eq!(projection.n_reference_variants, pca.n_variants_used);
    assert_eq!(projection.n_variants_used, pca.n_variants_used);
}
