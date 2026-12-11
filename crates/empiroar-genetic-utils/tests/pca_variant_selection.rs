//! Regression tests: `pca --variants` must never use a variant
//! outside the selection, whatever the `--block-size`.
//!
//! The leak occurs when a PCA processing block cuts through a stored parquet row
//! group: the partial segment, decoded without the id `RowFilter` and then
//! sliced by row position, so unlisted variants sharing that row group were
//! fed into the Gram matrix. These tests store variants in small row groups and
//! run PCA with block sizes that do and do not align to the row-group size.

use std::sync::Arc;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{run_pca, PcaConfig, PcaResult};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::variant_source::{
    InlineIds, ResolvedVariantList, SampleSetBinding, VariantSourceResolver,
};
use empiroar_storage::InMemoryStorageBackend;
use parquet::file::reader::{FileReader, SerializedFileReader};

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

/// Eight polymorphic variants stored as two row groups of four. Selecting only
/// `chr1:1:A:G` (v1) must yield exactly one variant regardless of block size.
///
/// Row-group size is 4 (`rows_per_batch(4)`). Block size 4 covers a whole row
/// group (the id filter is pushed down); block sizes 2 and 3 cut the row group,
/// which before the fix leaked the other rows in the cut group.
#[test]
fn pca_partial_row_group_respects_variant_selection() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = tmp.path().join("tiny.roar");
    let variants: Vec<_> = (1..=8)
        .map(|pos| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{pos}:A:G"));
            g.hets.add(1);
            g.encoded_homs.add(2);
            g
        })
        .collect();
    ParquetGenotypeRepository::build_dataset(
        &variants,
        vec!["s0".into(), "s1".into(), "s2".into()],
    )
    .output_path(dataset.to_str().unwrap())
    .rows_per_batch(4)
    .batches_per_file(2)
    .build()
    .unwrap();

    // Confirm the on-disk layout is two row groups of four, so a block size that
    // is not a multiple of four genuinely cuts a row group.
    let reader = SerializedFileReader::new(
        std::fs::File::open(dataset.join("chrom=chr1/part-0.parquet")).unwrap(),
    )
    .unwrap();
    let sizes: Vec<_> = reader
        .metadata()
        .row_groups()
        .iter()
        .map(|rg| rg.num_rows())
        .collect();
    assert_eq!(sizes, vec![4, 4]);

    for block_size in [4, 2, 3] {
        let mut config = PcaConfig::with_required_paths(
            dataset.to_str().unwrap(),
            tmp.path()
                .join(format!("pca_{block_size}"))
                .to_str()
                .unwrap(),
        );
        config.k = 1;
        config.block_size = block_size;
        config.variant_list = Some(variant_list(&["chr1:1:A:G".into()]));
        let result = run_pca(config).unwrap();
        assert_eq!(
            result.n_variants_used, 1,
            "block_size={block_size}: only the selected variant may be used"
        );
    }
}

/// A selected variant in each half of one cut row group must both be kept, and
/// nothing between them. v1 and v4 live in row group A (rows 0..4); block size 2
/// splits that group into rows [0,2) and [2,4), so the fix must apply the id set
/// to each partial segment independently.
#[test]
fn pca_selection_spanning_both_halves_of_a_cut_group() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = tmp.path().join("tiny.roar");
    let variants: Vec<_> = (1..=8)
        .map(|pos| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{pos}:A:G"));
            g.hets.add(1);
            g.encoded_homs.add(2);
            g
        })
        .collect();
    ParquetGenotypeRepository::build_dataset(
        &variants,
        vec!["s0".into(), "s1".into(), "s2".into()],
    )
    .output_path(dataset.to_str().unwrap())
    .rows_per_batch(4)
    .batches_per_file(2)
    .build()
    .unwrap();

    let mut config = PcaConfig::with_required_paths(
        dataset.to_str().unwrap(),
        tmp.path().join("pca_out").to_str().unwrap(),
    );
    config.k = 1;
    config.block_size = 2;
    config.compute_loadings = true;
    config.variant_list = Some(variant_list(&["chr1:1:A:G".into(), "chr1:4:A:G".into()]));
    let result = run_pca(config).unwrap();

    assert_eq!(result.n_variants_used, 2);
    let mut used: Vec<String> = result.variant_ids.clone().unwrap();
    used.sort();
    assert_eq!(
        used,
        vec!["chr1:1:A:G".to_string(), "chr1:4:A:G".to_string()]
    );
}

/// The PCA result must be independent of `--block-size` when a selection is
/// present: the eigenvalues, the variants used, and the leading-PC subspace must
/// match across block sizes that cut row groups (2, 3) and those that do not (4,
/// 100). Before the fix, cutting block sizes admitted unlisted variants and
/// changed all three.
#[test]
fn pca_scores_invariant_to_block_size_under_selection() {
    let tmp = tempfile::tempdir().unwrap();
    let n_samples = 24;
    let n_variants = 24;
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i:04}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            for s in 0..n_samples {
                match (s * 3 + v * 7) % 5 {
                    0 | 1 => {}
                    2 | 3 => g.hets.add(s as u32),
                    _ => g.encoded_homs.add(s as u32),
                }
            }
            g
        })
        .collect();
    let dataset = tmp.path().join("panel.roar");
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        // Row groups of four; block sizes 2 and 3 cut them, 4 and 100 do not.
        .output_path(dataset.to_str().unwrap())
        .rows_per_batch(4)
        .batches_per_file(2)
        .build()
        .unwrap();

    // A strict, scattered subset spanning several row groups.
    let selection: Vec<String> = [1000u32, 1002, 1005, 1010, 1017, 1022]
        .iter()
        .map(|p| format!("chr1:{p}:A:G"))
        .collect();

    let run = |block_size: usize| -> PcaResult {
        let mut config = PcaConfig::with_required_paths(
            dataset.to_str().unwrap(),
            tmp.path()
                .join(format!("out_{block_size}"))
                .to_str()
                .unwrap(),
        );
        config.k = 3;
        config.block_size = block_size;
        config.compute_loadings = true;
        config.variant_list = Some(variant_list(&selection));
        run_pca(config).unwrap()
    };

    let reference = run(100);
    assert_eq!(
        reference.n_variants_used,
        selection.len(),
        "all selected variants are polymorphic and must be used"
    );
    let mut ref_ids = reference.variant_ids.clone().unwrap();
    ref_ids.sort();
    let mut expected = selection.clone();
    expected.sort();
    assert_eq!(ref_ids, expected);

    for block_size in [2usize, 3, 4] {
        let result = run(block_size);
        assert_eq!(
            result.n_variants_used, reference.n_variants_used,
            "block_size={block_size}: variant count must match the whole-file run"
        );
        let mut ids = result.variant_ids.clone().unwrap();
        ids.sort();
        assert_eq!(
            ids, expected,
            "block_size={block_size}: exactly the selected variants must be used"
        );
        for k in 0..reference.eigenvalues.len() {
            let a = reference.eigenvalues[k];
            let b = result.eigenvalues[k];
            assert!(
                (a - b).abs() <= 1e-8 * a.abs().max(1.0),
                "block_size={block_size}: eigenvalue {k} differs: {a} vs {b}"
            );
        }
        // The score subspace must match. Individual eigenvectors can rotate
        // within a (near-)degenerate eigenspace or flip sign, so compare the
        // rotation- and sign-invariant score Gram S·Sᵀ instead of per-PC scores:
        // S·Sᵀ is unchanged by any orthogonal mixing of the score columns.
        let (max_diff, scale) = score_gram_diff(&reference, &result);
        assert!(
            max_diff <= 1e-6 * scale.max(1.0),
            "block_size={block_size}: score subspace differs (max |ΔS·Sᵀ|={max_diff}, scale={scale})"
        );
    }
}

/// Max absolute difference between the two runs' score Gram matrices `S·Sᵀ`
/// (`n_samples × n_samples`), and the reference Gram's max magnitude for a
/// relative tolerance. `S·Sᵀ[i][j] = Σ_k S[i,k]·S[j,k]` is invariant to any
/// orthogonal mixing of the score columns (sign flips and rotations within
/// degenerate eigenspaces), so it isolates real subspace changes from harmless
/// block-order numerical reordering.
fn score_gram_diff(a: &PcaResult, b: &PcaResult) -> (f64, f64) {
    let n = a.scores.nrows();
    let k = a.scores.ncols();
    let gram = |s: &PcaResult, i: usize, j: usize| -> f64 {
        (0..k).map(|c| s.scores[[i, c]] * s.scores[[j, c]]).sum()
    };
    let mut max_diff = 0.0_f64;
    let mut scale = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let x = gram(a, i, j);
            let y = gram(b, i, j);
            max_diff = max_diff.max((x - y).abs());
            scale = scale.max(x.abs());
        }
    }
    (max_diff, scale)
}
