use super::super::firth_path::{
    build_sparse_carrier_inputs, dense_fit_on_stored_alt, minor_allele_count_in_projection,
    restore_stored_alt_effect, use_sparse_firth_carrier_path, FirthNull, StoredAltGenotype,
};
use super::super::{
    assert_reused_scratch_matches_fresh, gapped_master, gapped_masters, FirthCarrierScratch,
    PrecomputedProjection, VectorizedBatchProcessorBuilder,
};
use super::{build_dense_residualized_inputs, fit_firth_with_canonical_compact_carriers};
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_core::phenotype::PhenotypeBitmap;
use ndarray::{Array1, Array2};
use std::sync::Arc;

fn bitmap_from_indices(indices: &[u32]) -> Bitmap {
    let mut bitmap = Bitmap::new();
    for idx in indices {
        bitmap.add(*idx);
    }
    bitmap
}

fn make_projection(weights: [f64; 2]) -> PrecomputedProjection {
    make_projection_with_cases(weights, &Bitmap::new())
}

/// Two samples on an intercept with null-fit `weights`, zero residuals and
/// master-space `cases`.
fn make_projection_with_cases(weights: [f64; 2], cases: &Bitmap) -> PrecomputedProjection {
    PrecomputedProjection::for_test(
        Array2::ones((2, 1)),
        vec![0, 1],
        Array1::from_vec(weights.to_vec()),
        Array1::zeros(2),
        cases.clone(),
    )
}

#[test]
fn build_sparse_carrier_inputs_collects_raw_het_carrier() {
    let cases = bitmap_from_indices(&[0]);
    let projection = make_projection_with_cases([10.0, 1.0], &cases);
    let variant = ETXRoaringGenotype::from_bitmaps(
        "chr1:1:A:G".to_string(),
        bitmap_from_indices(&[0]),
        Bitmap::new(),
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    let firth_offsets = Array1::from_vec(vec![0.2, -0.1]);
    let mut scratch = FirthCarrierScratch::default();

    build_sparse_carrier_inputs(
        StoredAltGenotype::from_scored(&variant),
        &projection,
        &firth_offsets,
        &mut scratch,
    )
    .expect("sparse carrier builder should succeed");

    // Genotype is kept RAW (not residualized): a het carrier is g = 1.0.
    assert_eq!(scratch.carrier_g, vec![1.0]);
    assert_eq!(scratch.carrier_y, vec![1.0]);
    assert_eq!(scratch.carrier_offset, vec![0.2]);
    // Logistic-null weight for the carrier (sample 0) and its covariate row
    // (intercept only) are captured for the residualization projection.
    assert_eq!(scratch.carrier_w0, vec![10.0]);
    assert_eq!(scratch.carrier_x, vec![1.0]);
}

#[test]
fn build_sparse_carrier_inputs_keeps_hom_alt_raw() {
    let cases = bitmap_from_indices(&[0]);
    let projection = make_projection_with_cases([10.0, 1.0], &cases);
    let variant = ETXRoaringGenotype::from_bitmaps(
        "chr1:1:A:G".to_string(),
        Bitmap::new(),
        bitmap_from_indices(&[0]),
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    let firth_offsets = Array1::zeros(2);
    let mut scratch = FirthCarrierScratch::default();

    build_sparse_carrier_inputs(
        StoredAltGenotype::from_scored(&variant),
        &projection,
        &firth_offsets,
        &mut scratch,
    )
    .expect("sparse carrier builder should succeed");

    // Hom-alt carrier is kept as raw g = 2.0.
    assert_eq!(scratch.carrier_g, vec![2.0]);
    assert_eq!(scratch.carrier_w0, vec![10.0]);
}

#[test]
fn build_sparse_carrier_inputs_imputes_missing_to_mean() {
    let cases = bitmap_from_indices(&[0]);
    let projection = make_projection_with_cases([10.0, 1.0], &cases);
    let variant = ETXRoaringGenotype::from_bitmaps(
        "chr1:1:A:G".to_string(),
        bitmap_from_indices(&[0]),
        Bitmap::new(),
        bitmap_from_indices(&[1]),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    let firth_offsets = Array1::zeros(2);
    let mut scratch = FirthCarrierScratch::default();

    build_sparse_carrier_inputs(
        StoredAltGenotype::from_scored(&variant),
        &projection,
        &firth_offsets,
        &mut scratch,
    )
    .expect("sparse carrier builder should succeed");

    // Raw model keeps both the het (g = 1.0) and the missing call imputed to
    // the mean dosage (1.0 here). Unlike the removed residualizing builder,
    // colinearity with the intercept does NOT drop carriers.
    assert_eq!(scratch.carrier_g, vec![1.0, 1.0]);
    assert_eq!(scratch.carrier_y, vec![1.0, 0.0]);
}

/// A worker's Firth scratch outlives the design it last fit. The sparse
/// carrier inputs, covariate rows included, match a fresh scratch's for a
/// design of another covariate count, cohort size or weight gate.
#[test]
fn a_reused_scratch_builds_sparse_inputs_like_a_fresh_one_across_design_shapes() {
    assert_reused_scratch_matches_fresh(
        |projection, variant, scratch: &mut FirthCarrierScratch| {
            let offsets = Array1::from_shape_fn(projection.n_samples, |i| 0.1 * i as f64 - 0.2);
            build_sparse_carrier_inputs(
                StoredAltGenotype::from_scored(variant),
                projection,
                &offsets,
                scratch,
            )
            .expect("sparse carrier builder should succeed");
            (
                scratch.carrier_x.clone(),
                scratch.carrier_g.clone(),
                scratch.carrier_y.clone(),
                scratch.carrier_offset.clone(),
                scratch.carrier_w0.clone(),
                scratch.fitted_minor_allele,
            )
        },
    );
}

/// Build an N-sample projection with a two-weight system: `weights`/`inv_xtwx`
/// are the logistic-null residualization weights, distinct from the Firth
/// offset used for the fit. Mirrors production, where the projection is built
/// from the logistic null while the fit runs at the Firth offset. Position `i`
/// is master sample [`gapped_master`]`(i)`; `cases` is in master space.
fn make_full_projection(
    x_filtered: Array2<f64>,
    logistic_weights: Array1<f64>,
    cases: &Bitmap,
) -> PrecomputedProjection {
    let n = x_filtered.nrows();
    PrecomputedProjection::for_test(
        x_filtered,
        (0..n).map(gapped_master).collect(),
        logistic_weights,
        Array1::zeros(n),
        cases.clone(),
    )
}

/// Production-wiring parity: the sparse carrier path must reproduce the dense
/// residualized path when the residualization weights (logistic) differ from
/// the fit baseline (Firth offset), with a large-scale covariate. This is the
/// exact two-weight regime the single-weight unit tests cannot cover.
#[test]
fn sparse_matches_dense_two_weight_production_wiring() {
    use crate::firth::{FirthConfig, FirthSolver};
    // Realistic N so the MAC/N background residual is small, matching the
    // production regime where the sparse and dense paths agree tightly. (At
    // tiny N the O((beta * MAC/N)^2) linearization error dominates; the
    // dedicated sweep test characterizes that boundary behavior.)
    let n = 20000usize;
    let p = 3usize;
    let mut x = Array2::<f64>::zeros((n, p));
    let mut logistic_w = Array1::<f64>::zeros(n);
    let mut firth_offset = Array1::<f64>::zeros(n);
    let mut cases = Bitmap::new();
    for i in 0..n {
        let t = (i as f64) / (n as f64) - 0.5;
        x[[i, 0]] = 1.0;
        x[[i, 1]] = 2.0 * t;
        // A second, well-scaled covariate not collinear with x1.
        x[[i, 2]] = (i % 5) as f64 - 2.0;
        // Logistic-null linear predictor and its IRLS weight.
        let eta_l = -2.0 + 0.4 * x[[i, 1]] - 0.2 * x[[i, 2]];
        let pi_l = 1.0 / (1.0 + (-eta_l).exp());
        logistic_w[i] = pi_l * (1.0 - pi_l);
        // Firth offset: a distinct linear predictor (different weight system).
        firth_offset[i] = -2.2 + 0.3 * x[[i, 1]] - 0.15 * x[[i, 2]];
        if (i * 7 + 3) % 5 == 0 {
            cases.add(i as u32);
        }
    }
    // 20 het carriers spread across the cohort, several of them cases.
    let mut hets = Bitmap::new();
    for k in 0..20 {
        let i = k * (n / 20);
        hets.add(i as u32);
        if k % 3 == 0 {
            cases.add(i as u32);
        }
    }
    let [cases, hets] = [&cases, &hets].map(|positions| gapped_masters(positions.iter()));
    let projection = make_full_projection(x, logistic_w, &cases);
    let variant = ETXRoaringGenotype::from_bitmaps(
        "chr21:1:A:G".to_string(),
        hets,
        Bitmap::new(),
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    let phenotype = PhenotypeBitmap {
        id: "phe1".to_string(),
        cases,
        missing: Bitmap::new(),
    };
    // Production convergence tolerances: an absolute score limit of 1e-10
    // never converges at this N, and production uses the defaults.
    let config = FirthConfig::default();

    // Dense reference via the production dense wiring.
    let mut dscratch = FirthCarrierScratch::default();
    build_dense_residualized_inputs(
        &variant,
        &phenotype,
        &projection,
        &firth_offset,
        &mut dscratch,
    )
    .expect("dense inputs");
    let solver = FirthSolver::new();
    let dense = solver
        .fit_snp_from_carriers(
            &dscratch.carrier_g,
            &dscratch.carrier_y,
            &dscratch.carrier_offset,
            dscratch.dense_dev_non_carriers,
            &config,
        )
        .expect("dense fit");

    // Sparse via the production sparse wiring.
    let mut sscratch = FirthCarrierScratch::default();
    build_sparse_carrier_inputs(
        StoredAltGenotype::from_scored(&variant),
        &projection,
        &firth_offset,
        &mut sscratch,
    )
    .expect("sparse inputs");
    let moments = super::super::compute_firth_null_moments(&projection, &firth_offset);
    let inputs = crate::firth::sparse_carrier::SparseFirthInputs {
        carrier_g: &sscratch.carrier_g,
        carrier_y: &sscratch.carrier_y,
        carrier_offset: &sscratch.carrier_offset,
        carrier_x: &sscratch.carrier_x,
        carrier_w_log: &sscratch.carrier_w0,
        n_covars: p,
        inv_xtwx_log: &projection.inv_xtwx,
        moments: &moments,
    };
    let sparse =
        crate::firth::sparse_carrier::fit_sparse_firth(&inputs, &config).expect("sparse fit");

    let dbeta = (sparse.effect - dense.effect).abs();
    assert!(
        dbeta < 2e-3,
        "two-weight beta mismatch: sparse {} dense {} diff {:.3e}",
        sparse.effect,
        dense.effect,
        dbeta
    );
}

/// A genotype that is already minor-coded still fits that rare allele.
/// Sparse and dense agree on it, and the builder does not negate beta:
/// mean dosage is below 1, so `fitted_minor_allele` stays false.
#[test]
fn sparse_matches_dense_on_recoded_alt_major() {
    use crate::firth::{FirthConfig, FirthSolver};
    let n = 20000usize;
    let p = 3usize;
    let mut x = Array2::<f64>::zeros((n, p));
    let mut logistic_w = Array1::<f64>::zeros(n);
    let mut firth_offset = Array1::<f64>::zeros(n);
    let mut cases = Bitmap::new();
    for i in 0..n {
        let t = (i as f64) / (n as f64) - 0.5;
        x[[i, 0]] = 1.0;
        x[[i, 1]] = 2.0 * t;
        x[[i, 2]] = (i % 5) as f64 - 2.0;
        let eta_l = -2.0 + 0.4 * x[[i, 1]] - 0.2 * x[[i, 2]];
        let pi_l = 1.0 / (1.0 + (-eta_l).exp());
        logistic_w[i] = pi_l * (1.0 - pi_l);
        firth_offset[i] = -2.2 + 0.3 * x[[i, 1]] - 0.15 * x[[i, 2]];
        if (i * 7 + 3) % 5 == 0 {
            cases.add(i as u32);
        }
    }
    // Alt-major variant: samples [10, n) are hom-ALT (common). The rare minor
    // allele sits in 6 hets and 4 ref-homozygotes (indices 0..10).
    let mut encoded_homs = Bitmap::new();
    for i in 10..n {
        encoded_homs.add(i as u32);
    }
    let mut hets = Bitmap::new();
    for i in 0..6 {
        hets.add(i as u32);
        if i % 2 == 0 {
            cases.add(i as u32);
        }
    }
    // indices 6..10 remain ref-homozygotes (g_alt = 0).
    let [cases, hets, encoded_homs] =
        [&cases, &hets, &encoded_homs].map(|positions| gapped_masters(positions.iter()));
    let projection = make_full_projection(x, logistic_w, &cases);
    let alt_major_variant = ETXRoaringGenotype::from_bitmaps(
        "chr21:9:A:G".to_string(),
        hets,
        encoded_homs,
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    // This test recodes the variant before Firth sees it.
    let variant = super::super::shared::recode_variant_to_minor_allele_genotype(
        &alt_major_variant,
        gapped_master(n) as u32,
    );
    let phenotype = PhenotypeBitmap {
        id: "phe1".to_string(),
        cases,
        missing: Bitmap::new(),
    };
    let config = FirthConfig::default();

    let mut dscratch = FirthCarrierScratch::default();
    build_dense_residualized_inputs(
        &variant,
        &phenotype,
        &projection,
        &firth_offset,
        &mut dscratch,
    )
    .expect("dense inputs");
    let solver = FirthSolver::new();
    let dense = solver
        .fit_snp_from_carriers(
            &dscratch.carrier_g,
            &dscratch.carrier_y,
            &dscratch.carrier_offset,
            dscratch.dense_dev_non_carriers,
            &config,
        )
        .expect("dense fit");

    let mut sscratch = FirthCarrierScratch::default();
    build_sparse_carrier_inputs(
        StoredAltGenotype::from_scored(&variant),
        &projection,
        &firth_offset,
        &mut sscratch,
    )
    .expect("sparse inputs");
    // The rare set (6 hets + 4 ref-homs) drives the carrier count, not the
    // ~19990 common ref-homozygotes that now form the g = 0 background.
    assert_eq!(sscratch.carrier_g.len(), 10);
    let moments = super::super::compute_firth_null_moments(&projection, &firth_offset);
    let inputs = crate::firth::sparse_carrier::SparseFirthInputs {
        carrier_g: &sscratch.carrier_g,
        carrier_y: &sscratch.carrier_y,
        carrier_offset: &sscratch.carrier_offset,
        carrier_x: &sscratch.carrier_x,
        carrier_w_log: &sscratch.carrier_w0,
        n_covars: p,
        inv_xtwx_log: &projection.inv_xtwx,
        moments: &moments,
    };
    let sparse =
        crate::firth::sparse_carrier::fit_sparse_firth(&inputs, &config).expect("sparse fit");

    // Both fit the cohort-minor recoded genotype: betas match directly, no
    // negation.
    let dbeta = (sparse.effect - dense.effect).abs();
    assert!(
        dbeta < 2e-3,
        "recoded alt-major beta mismatch: sparse {} dense {} diff {:.3e}",
        sparse.effect,
        dense.effect,
        dbeta
    );
    let dse = (sparse.standard_error - dense.standard_error).abs();
    assert!(
        dse < 2e-3,
        "recoded alt-major SE mismatch: sparse {} dense {} diff {:.3e}",
        sparse.standard_error,
        dense.standard_error,
        dse
    );
}

/// Stored ALT is major and the rare allele is REF. The
/// production dispatcher sees this row with harmonization off, so the
/// genotype is still ALT-coded. Sparse Firth must still fit the rare
/// allele: its ALT-oriented beta matches dense Firth on the same
/// ALT-coded genotype, and matches the negated minor-coded sparse fit.
/// The carrier set is the rare REF copies, not the common ALT homozygotes.
#[test]
fn sparse_on_stored_alt_major_matches_dense_alt_beta() {
    use crate::firth::{FirthConfig, FirthSolver};
    let n = 20000usize;
    let p = 3usize;
    // 6 hets and 4 ref-homozygotes. Everyone else is hom-ALT, so mean
    // dosage is above 1 and MAC is the REF copies (14), under the
    // default sparse threshold of 50.
    let (projection, firth_offset, cases, variant) = stored_alt_major_fixture(n);
    let phenotype = PhenotypeBitmap {
        id: "phe1".to_string(),
        cases,
        missing: Bitmap::new(),
    };
    let config = FirthConfig::default();

    let mut dscratch = FirthCarrierScratch::default();
    build_dense_residualized_inputs(
        &variant,
        &phenotype,
        &projection,
        &firth_offset,
        &mut dscratch,
    )
    .expect("dense inputs");
    let solver = FirthSolver::new();
    let dense = solver
        .fit_snp_from_carriers(
            &dscratch.carrier_g,
            &dscratch.carrier_y,
            &dscratch.carrier_offset,
            dscratch.dense_dev_non_carriers,
            &config,
        )
        .expect("dense fit");

    let mut sscratch = FirthCarrierScratch::default();
    build_sparse_carrier_inputs(
        StoredAltGenotype::from_scored(&variant),
        &projection,
        &firth_offset,
        &mut sscratch,
    )
    .expect("sparse inputs");
    // Rare REF copies: 6 hets + 4 ref-homozygotes. The common ALT
    // homozygotes are the dosage-0 background of the minor coding and
    // must not be visited.
    assert_eq!(sscratch.carrier_g.len(), 10);
    let moments = super::super::compute_firth_null_moments(&projection, &firth_offset);
    let inputs = crate::firth::sparse_carrier::SparseFirthInputs {
        carrier_g: &sscratch.carrier_g,
        carrier_y: &sscratch.carrier_y,
        carrier_offset: &sscratch.carrier_offset,
        carrier_x: &sscratch.carrier_x,
        carrier_w_log: &sscratch.carrier_w0,
        n_covars: p,
        inv_xtwx_log: &projection.inv_xtwx,
        moments: &moments,
    };
    let sparse =
        crate::firth::sparse_carrier::fit_sparse_firth(&inputs, &config).expect("sparse fit");
    // Production negates once in the dispatcher. This test calls the
    // solver directly, so it applies that same negation here. The
    // dispatcher itself is covered by
    // `dispatcher_on_stored_alt_major_matches_dense_alt`.
    let sparse_alt_beta = if sscratch.fitted_minor_allele {
        -sparse.effect
    } else {
        sparse.effect
    };
    assert!(
        sscratch.fitted_minor_allele,
        "stored ALT is major; the sparse walk must fit the rare allele"
    );

    let dbeta = (sparse_alt_beta - dense.effect).abs();
    assert!(
        dbeta < 2e-3,
        "stored alt-major beta mismatch: sparse-alt {} dense {} diff {:.3e}",
        sparse_alt_beta,
        dense.effect,
        dbeta
    );

    let recoded = super::super::shared::recode_variant_to_minor_allele_genotype(
        &variant,
        gapped_master(n) as u32,
    );
    let mut rscratch = FirthCarrierScratch::default();
    build_sparse_carrier_inputs(
        StoredAltGenotype::from_scored(&recoded),
        &projection,
        &firth_offset,
        &mut rscratch,
    )
    .expect("recoded sparse inputs");
    let rinputs = crate::firth::sparse_carrier::SparseFirthInputs {
        carrier_g: &rscratch.carrier_g,
        carrier_y: &rscratch.carrier_y,
        carrier_offset: &rscratch.carrier_offset,
        carrier_x: &rscratch.carrier_x,
        carrier_w_log: &rscratch.carrier_w0,
        n_covars: p,
        inv_xtwx_log: &projection.inv_xtwx,
        moments: &moments,
    };
    let recoded_fit = crate::firth::sparse_carrier::fit_sparse_firth(&rinputs, &config)
        .expect("recoded sparse fit");
    assert!(
        !rscratch.fitted_minor_allele,
        "a pre-recoded minor genotype is already the rare allele"
    );
    let recoded_alt_beta = -recoded_fit.effect;
    let drecoded = (sparse_alt_beta - recoded_alt_beta).abs();
    assert!(
        drecoded < 1e-9,
        "minor-coded restoration drifted: stored-alt {} recoded-alt {} diff {:.3e}",
        sparse_alt_beta,
        recoded_alt_beta,
        drecoded
    );
}

/// Dispatcher variant. The same stored-ALT-major fixture goes through
/// `fit_firth_with_canonical_compact_carriers`, so the production negation
/// (not a test-local `-effect`) is what the assertion sees.
#[test]
fn dispatcher_on_stored_alt_major_matches_dense_alt() {
    use crate::vectorized_batch_processor::VectorizedBatchConfig;

    let n = 20000usize;
    let (mut projection, firth_offset, cases, variant) = stored_alt_major_fixture(n);
    projection.firth = Ok(FirthNull::from_offsets(firth_offset.clone()));
    let phenotype = PhenotypeBitmap {
        id: "phe_dispatcher".to_string(),
        cases,
        missing: Bitmap::new(),
    };
    let sample_ids: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
    let processor = VectorizedBatchProcessorBuilder::new(
        sample_ids,
        VectorizedBatchConfig::default(),
        Arc::new(crate::error_ledger::NoOpGwasRecorder),
        DatasetGenotypeCoding::STANDARD,
    )
    .build()
    .expect("processor");

    let dispatched = fit_firth_with_canonical_compact_carriers(
        &processor,
        StoredAltGenotype::from_scored(&variant),
        &phenotype,
        projection.firth_null().expect("Firth null state"),
        None,
    )
    .expect("dispatcher fit");
    assert!(dispatched.converged);

    let dense = dense_fit_on_stored_alt(&variant, &phenotype, &projection, &firth_offset)
        .expect("dense fit");
    let dbeta = (dispatched.beta - dense.effect).abs();
    assert!(
        dbeta < 2e-3,
        "dispatcher beta {} dense {} diff {:.3e}",
        dispatched.beta,
        dense.effect,
        dbeta
    );
    let expected_or = dispatched.beta.exp();
    let or_vs_self = (dispatched.odds_ratio - expected_or).abs() / expected_or.abs().max(1.0);
    assert!(
        or_vs_self < 1e-12,
        "dispatcher odds ratio {} is not exp(beta {})",
        dispatched.odds_ratio,
        dispatched.beta
    );
    let dense_or = dense.effect.exp();
    let or_vs_dense = (dispatched.odds_ratio - dense_or).abs() / dense_or.abs().max(1.0);
    // exp is locally Lipschitz: a 2e-3 beta tolerance is about 0.3% on the
    // odds ratio at the effect sizes this fixture produces.
    assert!(
        or_vs_dense < 5e-3,
        "dispatcher odds ratio {} dense exp(beta) {} rel {:.3e}",
        dispatched.odds_ratio,
        dense_or,
        or_vs_dense
    );
}

/// A sample in the projection bitmap with a zero logistic weight is not
/// in the score-path regression set. Sparse MAC and the rare-allele walk
/// must drop it too. Counting the wider bitmap would treat that sample as
/// a rare REF hom and can flip the solver choice.
#[test]
fn gated_rare_carrier_stays_out_of_sparse_walk() {
    let n = 64usize;
    let (mut projection, firth_offset, _cases, variant) = stored_alt_major_fixture(n);
    let gated = gapped_master(0) as u32;
    assert!(
        variant.hets.contains(gated),
        "position 0 is a rare het in the fixture"
    );
    let mut regression = projection.projection_samples_bitmap.clone();
    regression.remove(gated);
    projection.nonzero_weight_mask = regression;
    projection.weights[0] = 0.0;
    projection.gate_is_full = false;
    // The same projection with the weight gate covering every sample.
    let ungated = || {
        let (mut wide, _, _, _) = stored_alt_major_fixture(n);
        wide.weights[0] = 0.0;
        wide.nonzero_weight_mask = wide.projection_samples_bitmap.clone();
        wide.gate_is_full = true;
        wide
    };

    let ungated_mac = minor_allele_count_in_projection(&variant, &ungated());
    let gated_mac = minor_allele_count_in_projection(&variant, &projection);
    assert!(
        gated_mac < ungated_mac,
        "dropping the rare het must reduce MAC: gated {gated_mac} wide {ungated_mac}"
    );

    let mut sparse_scratch = FirthCarrierScratch::default();
    build_sparse_carrier_inputs(
        StoredAltGenotype::from_scored(&variant),
        &projection,
        &firth_offset,
        &mut sparse_scratch,
    )
    .expect("sparse inputs");
    assert!(
        !sparse_scratch.rare_hom_indices.contains(&gated),
        "a gated sample must not become a rare REF hom"
    );
    assert!(
        sparse_scratch.carrier_y.len() < ungated_mac as usize,
        "the gated het must not enter the carrier walk"
    );

    let mut ungated_scratch = FirthCarrierScratch::default();
    let ungated_projection = ungated();
    build_sparse_carrier_inputs(
        StoredAltGenotype::from_scored(&variant),
        &ungated_projection,
        &firth_offset,
        &mut ungated_scratch,
    )
    .expect("ungated sparse inputs");
    assert!(
        ungated_scratch.carrier_y.len() > sparse_scratch.carrier_y.len(),
        "the weight gate must remove a carrier the projection bitmap still contains"
    );
    // N = 64 is below the size where the sparse linearization matches dense
    // Firth to 2e-3. Solver agreement on a gated cohort is
    // `gated_sparse_beta_matches_dense`.
}

/// A gated sample stays in the projection bitmap and out of the weight
/// mask. Sparse moments and dense residualization must drop it, so the
/// two betas still agree. Leaving the sample in the null moments counts
/// it as dosage-0 background.
#[test]
fn gated_sparse_beta_matches_dense() {
    use crate::firth::{FirthConfig, FirthSolver};
    let n = 20_000usize;
    let (mut projection, firth_offset, cases, variant) = stored_alt_major_fixture(n);
    let gated = gapped_master(0) as u32;
    assert!(variant.hets.contains(gated));
    let mut regression = projection.projection_samples_bitmap.clone();
    regression.remove(gated);
    projection.nonzero_weight_mask = regression;
    projection.weights[0] = 0.0;
    projection.gate_is_full = false;
    // Production builds inv_xtwx on the weight mask. Zeroing the weight
    // after the fixture inverse would leave the gated row in the
    // residualization both solvers share.
    {
        use ndarray_linalg::Inverse;
        let rows = projection.design.matrix().clone();
        let n_rows = rows.nrows();
        let p = projection.design.n_covars();
        let mut xtwx = ndarray::Array2::<f64>::zeros((p, p));
        for i in 0..n_rows {
            if !projection
                .nonzero_weight_mask
                .contains(gapped_master(i) as u32)
            {
                continue;
            }
            let w = projection.weights[i];
            for a in 0..p {
                for b in 0..p {
                    xtwx[[a, b]] += w * rows[[i, a]] * rows[[i, b]];
                }
            }
        }
        projection.inv_xtwx = xtwx.inv().expect("gated X'WX invertible");
    }

    let phenotype = PhenotypeBitmap {
        id: "phe1".to_string(),
        cases,
        missing: Bitmap::new(),
    };
    let config = FirthConfig::default();

    let mut dscratch = FirthCarrierScratch::default();
    build_dense_residualized_inputs(
        &variant,
        &phenotype,
        &projection,
        &firth_offset,
        &mut dscratch,
    )
    .expect("dense inputs");
    let dense = FirthSolver::new()
        .fit_snp_from_carriers(
            &dscratch.carrier_g,
            &dscratch.carrier_y,
            &dscratch.carrier_offset,
            dscratch.dense_dev_non_carriers,
            &config,
        )
        .expect("dense fit");

    let mut sscratch = FirthCarrierScratch::default();
    build_sparse_carrier_inputs(
        StoredAltGenotype::from_scored(&variant),
        &projection,
        &firth_offset,
        &mut sscratch,
    )
    .expect("sparse inputs");
    assert!(
        sscratch.carrier_y.len() < 10,
        "the gated het must not enter the carrier walk: {}",
        sscratch.carrier_y.len()
    );
    let moments = super::super::compute_firth_null_moments(&projection, &firth_offset);
    assert_eq!(
        moments.n_samples,
        (n - 1) as f64,
        "null moments must drop the gated projection row"
    );
    let inputs = crate::firth::sparse_carrier::SparseFirthInputs {
        carrier_g: &sscratch.carrier_g,
        carrier_y: &sscratch.carrier_y,
        carrier_offset: &sscratch.carrier_offset,
        carrier_x: &sscratch.carrier_x,
        carrier_w_log: &sscratch.carrier_w0,
        n_covars: projection.design.n_covars(),
        inv_xtwx_log: &projection.inv_xtwx,
        moments: &moments,
    };
    let sparse =
        crate::firth::sparse_carrier::fit_sparse_firth(&inputs, &config).expect("sparse fit");
    let sparse_alt = if sscratch.fitted_minor_allele {
        -sparse.effect
    } else {
        sparse.effect
    };
    let dbeta = (sparse_alt - dense.effect).abs();
    assert!(
        dbeta < 2e-3,
        "gated sparse beta {sparse_alt} dense {} diff {dbeta:.3e}",
        dense.effect
    );
}

/// Finite and saturated odds ratios invert with the sign. A non-converged
/// row is left alone even when the walk fitted the rare allele.
#[test]
fn restore_stored_alt_effect_inverts_converged_odds_ratio() {
    let mut finite = crate::streaming_firth::StreamingFirthResult {
        beta: 0.4,
        standard_error: 0.1,
        p_value: 0.01,
        odds_ratio: 0.4_f64.exp(),
        chi_square: 4.0,
        converged: true,
    };
    restore_stored_alt_effect(&mut finite, true);
    assert!((finite.beta - -0.4).abs() < 1e-15);
    assert!((finite.odds_ratio - (-0.4_f64).exp()).abs() < 1e-12);

    let mut zero = crate::streaming_firth::StreamingFirthResult {
        beta: f64::NEG_INFINITY,
        standard_error: f64::NAN,
        p_value: 0.0,
        odds_ratio: 0.0,
        chi_square: f64::INFINITY,
        converged: true,
    };
    restore_stored_alt_effect(&mut zero, true);
    assert!(zero.beta.is_infinite() && zero.beta.is_sign_positive());
    assert!(zero.odds_ratio.is_infinite() && zero.odds_ratio.is_sign_positive());

    let mut infinite = crate::streaming_firth::StreamingFirthResult {
        beta: f64::INFINITY,
        standard_error: f64::NAN,
        p_value: 0.0,
        odds_ratio: f64::INFINITY,
        chi_square: f64::INFINITY,
        converged: true,
    };
    restore_stored_alt_effect(&mut infinite, true);
    assert!(infinite.beta.is_infinite() && infinite.beta.is_sign_negative());
    assert_eq!(infinite.odds_ratio, 0.0);

    let mut failed = crate::streaming_firth::StreamingFirthResult {
        beta: 1.5,
        standard_error: f64::NAN,
        p_value: f64::NAN,
        odds_ratio: 1.5_f64.exp(),
        chi_square: f64::NAN,
        converged: false,
    };
    restore_stored_alt_effect(&mut failed, true);
    assert_eq!(failed.beta, 1.5);
    assert_eq!(failed.odds_ratio, 1.5_f64.exp());
}

/// Stored-ALT-major fixture shared by the solver-level and dispatcher
/// tests. Mean dosage is above 1 and MAC is the REF copies (14).
fn stored_alt_major_fixture(
    n: usize,
) -> (
    PrecomputedProjection,
    Array1<f64>,
    Bitmap,
    ETXRoaringGenotype,
) {
    let p = 3usize;
    let mut x = Array2::<f64>::zeros((n, p));
    let mut logistic_w = Array1::<f64>::zeros(n);
    let mut firth_offset = Array1::<f64>::zeros(n);
    let mut cases = Bitmap::new();
    for i in 0..n {
        let t = (i as f64) / (n as f64) - 0.5;
        x[[i, 0]] = 1.0;
        x[[i, 1]] = 2.0 * t;
        x[[i, 2]] = (i % 5) as f64 - 2.0;
        let eta_l = -2.0 + 0.4 * x[[i, 1]] - 0.2 * x[[i, 2]];
        let pi_l = 1.0 / (1.0 + (-eta_l).exp());
        logistic_w[i] = pi_l * (1.0 - pi_l);
        firth_offset[i] = -2.2 + 0.3 * x[[i, 1]] - 0.15 * x[[i, 2]];
        if (i * 7 + 3) % 5 == 0 {
            cases.add(i as u32);
        }
    }
    let mut encoded_homs = Bitmap::new();
    for i in 10..n {
        encoded_homs.add(i as u32);
    }
    let mut hets = Bitmap::new();
    for i in 0..6 {
        hets.add(i as u32);
        if i % 2 == 0 {
            cases.add(i as u32);
        }
    }
    let [cases, hets, encoded_homs] =
        [&cases, &hets, &encoded_homs].map(|positions| gapped_masters(positions.iter()));
    let projection = make_full_projection(x, logistic_w, &cases);
    let variant = ETXRoaringGenotype::from_bitmaps(
        "chr21:9:A:G".to_string(),
        hets,
        encoded_homs,
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    (projection, firth_offset, cases, variant)
}

#[test]
fn sparse_path_selected_for_low_mac_threshold_logic() {
    let projection = make_projection([1.0, 1.0]);
    let low_mac_variant = ETXRoaringGenotype::from_bitmaps(
        "chr1:1:A:G".to_string(),
        bitmap_from_indices(&[0]),
        Bitmap::new(),
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    let high_mac_variant = ETXRoaringGenotype::from_bitmaps(
        "chr1:2:A:G".to_string(),
        bitmap_from_indices(&[0, 1]),
        Bitmap::new(),
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );

    let low_mac = minor_allele_count_in_projection(&low_mac_variant, &projection);
    let high_mac = minor_allele_count_in_projection(&high_mac_variant, &projection);

    assert_eq!(low_mac, 1);
    assert_eq!(high_mac, 2);
    let threshold = 2_u64;
    assert!(use_sparse_firth_carrier_path(low_mac, threshold));
    assert!(!use_sparse_firth_carrier_path(high_mac, threshold));
    assert!(!use_sparse_firth_carrier_path(threshold, threshold));
    // Cross-ancestry eligibility admits projection MAC >= 100. That regime
    // must stay on the dense residualized solver; the sparse path is an
    // approximation whose error grows toward the MAC-50 cutoff.
    assert!(!use_sparse_firth_carrier_path(100, 50));
    assert!(use_sparse_firth_carrier_path(49, 50));
}
