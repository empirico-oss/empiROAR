use std::cell::RefCell;
use std::sync::Arc;

use crate::ResultStatus;

use super::quantitative_group::{QtTraitGroup, QtTraitGroups};
use super::quantitative_walk::{GenotypeClasses, GroupWalk, QtCarrierMoments};
use super::*;
use crate::vectorized_batch_processor::RowsByMaster;

/// Dense per-sample reference for the group walk's carrier sums.
///
/// The production kernel does not walk every cohort sample. Tests keep this
/// scan so a gapped cohort with overlapping genotype bitmaps can prove the
/// carrier reduction matches hom-alt > het > missing dosage resolution.
#[cfg(test)]
#[inline]
fn accumulate_qt_sums_unrolled(
    parquet_alt: empiroar_core::genotype_orientation::ParquetAltCoded<'_>,
    sample_indices: &[usize],
    adjusted_y_local: &[f64],
    mean_genotype: f64,
) -> (u32, f64, f64, f64, f64, f64) {
    let mut n_regression = 0u32;
    let mut sum_g = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut sum_gg = 0.0f64;
    let mut sum_gy = 0.0f64;
    let mut sum_yy = 0.0f64;

    let mut i = 0usize;
    while i + 4 <= sample_indices.len() {
        let mut j = 0usize;
        while j < 4 {
            let local_idx = i + j;
            let sample_idx = sample_indices[local_idx] as u32;
            let g = super::shared::resolve_genotype_from_parquet_alt(
                parquet_alt,
                sample_idx,
                mean_genotype,
            );
            let y = adjusted_y_local[local_idx];
            n_regression += 1;
            sum_g += g;
            sum_y += y;
            sum_gg += g * g;
            sum_gy += g * y;
            sum_yy += y * y;
            j += 1;
        }
        i += 4;
    }

    while i < sample_indices.len() {
        let sample_idx = sample_indices[i] as u32;
        let g = super::shared::resolve_genotype_from_parquet_alt(
            parquet_alt,
            sample_idx,
            mean_genotype,
        );
        let y = adjusted_y_local[i];
        n_regression += 1;
        sum_g += g;
        sum_y += y;
        sum_gg += g * g;
        sum_gy += g * y;
        sum_yy += y * y;
        i += 1;
    }

    (n_regression, sum_g, sum_y, sum_gg, sum_gy, sum_yy)
}

/// A group of one trait per `(cohort, y_by_master)`, each with an
/// intercept-only transform. `y_by_master` is finite on its cohort. For tests
/// that exercise the walk without a covariate fit.
#[cfg(test)]
pub(super) fn bare_group_of(traits: &[(&croaring::Bitmap, &[f64])]) -> QtTraitGroup {
    use super::quantitative_fit::QtCovariateTransform;
    use super::quantitative_group::{QtTraitFit, QtTraitGroupBuilder};

    let n_master = traits[0].1.len();
    let intercept = ndarray::Array2::<f64>::ones((n_master, 1));
    let rows: Vec<usize> = (0..n_master).collect();
    let mut builder = QtTraitGroupBuilder::new(n_master, traits.len());
    for (i, (cohort, y_by_master)) in traits.iter().enumerate() {
        builder.push(QtTraitFit {
            pack: QtPrecomputedPack {
                phenotype_id: format!("adapter{i}"),
                cohort: PhenotypeEligibleCohort::build((*cohort).clone(), None, |_, _| {}),
                sum_yy: 0.0,
                q_y: Vec::new(),
                transform: Arc::new(
                    QtCovariateTransform::fit_for_test(&intercept, &rows, &[0]).expect("transform"),
                ),
                residual_scale: 1.0,
            },
            y_by_master: y_by_master.to_vec(),
        });
    }
    builder.finish()
}

/// [`bare_group_of`] for a single trait.
#[cfg(test)]
pub(super) fn bare_group(cohort: &croaring::Bitmap, y_by_master: &[f64]) -> QtTraitGroup {
    bare_group_of(&[(cohort, y_by_master)])
}

/// The walk's moments for trait 0 of `group` over the given classes.
#[cfg(test)]
pub(super) fn carrier_moments(
    group: &QtTraitGroup,
    classes: (&croaring::Bitmap, &croaring::Bitmap, &croaring::Bitmap),
    covariates: RowsByMaster<'_>,
    x_t_g: &mut Vec<f64>,
) -> QtCarrierMoments {
    let (homs, hets, missings) = classes;
    let mut walk = GroupWalk::default();
    walk.run(
        group,
        &GenotypeClasses::from_bitmaps(homs, hets, missings),
        covariates,
    );
    walk.carriers(0, group.packs()[0].cohort.count())
        .moments(x_t_g)
}

/// Test adapter: the group walk's moments for a single trait, plus the
/// pack-constant response sums, in the same tuple shape as
/// [`accumulate_qt_sums_unrolled`]. `y_by_master` is finite on the cohort.
#[cfg(test)]
fn accumulate_qt_sums_from_carriers(
    variant: &empiroar_core::genetic_utils::ETXRoaringGenotype,
    cohort: &croaring::Bitmap,
    y_by_master: &[f64],
) -> (u32, f64, f64, f64, f64, f64) {
    let n_master = y_by_master.len();
    let group = bare_group(cohort, y_by_master);
    let no_covariates = ndarray::Array2::<f64>::zeros((n_master, 0));
    let mut walk = GroupWalk::default();
    walk.run(
        &group,
        &GenotypeClasses::new(variant),
        RowsByMaster::new(&no_covariates, n_master).expect("one row per master sample"),
    );
    let carriers = walk.carriers(0, cohort.cardinality() as u32);
    let moments = carriers.moments(&mut Vec::new());
    let mut sum_y = 0.0;
    let mut sum_yy = 0.0;
    for &y in y_by_master {
        if y.is_finite() {
            sum_y += y;
            sum_yy += y * y;
        }
    }
    (
        moments.n,
        carriers.sum_g(),
        sum_y,
        moments.sum_gg,
        moments.sum_gy,
        sum_yy,
    )
}

/// Solve a 3×3 positive-definite system. The quantitative tests use this
/// so the expected slope is an independent normal equation, not a second
/// call to the kernel's projection.
#[cfg(test)]
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for col in 0..3 {
        let mut pivot = col;
        for row in (col + 1)..3 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let div = a[col][col];
        assert!(div.abs() > 1e-12, "singular 3x3 test system");
        for row in (col + 1)..3 {
            let factor = a[row][col] / div;
            for k in col..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 3];
    for row in (0..3).rev() {
        let mut acc = b[row];
        for col in (row + 1)..3 {
            acc -= a[row][col] * x[col];
        }
        x[row] = acc / a[row][row];
    }
    x
}

/// Fraction of `gᵀg` below which `gᵀ(I − QQᵀ)g` is indistinguishable from
/// roundoff. Forming `‖Qᵀg‖²` loses at most about `u · κ · gᵀg`,
/// with `u` the f64 unit roundoff and `κ` the condition number of the
/// unit-norm covariate design. That bound reaches the floor near `κ = 1e6`,
/// but it is loose: the k = 20 oracle's design has `κ ≈ 3e6` and leaves a
/// covariate copy at `s_gg / gᵀg ≈ 1e-14`. A genotype `g = c + δ e_j` that
/// leaves the span of the covariates `c` at one carrier `j` keeps
/// `s_gg = δ² (1 − h_jj)`, with `h_jj` the leverage of `j`, a ratio of
/// `δ² (1 − h_jj) / gᵀg`: about `1e-6` at `n = 500_000`.
const QT_RESIDUAL_VARIANCE_FLOOR: f64 = 1e-10;

/// The genotype lies in the covariate span to working precision. The
/// absolute `1e-12` keeps every genotype the earlier absolute-only rule
/// skipped; it binds only when `gᵀg < 1e-2`, which needs a genotype whose
/// only dosage is mean-imputed missing calls.
#[inline]
fn genotype_in_covariate_span(s_gg: f64, sum_gg: f64) -> bool {
    s_gg < 1e-12 || s_gg <= QT_RESIDUAL_VARIANCE_FLOOR * sum_gg
}

/// `(beta, se)` in phenotype units, or `None` when the genotype has no
/// residual variance left after the covariates or no residual df.
///
/// den = gᵀ(I − QQᵀ)g = Σg² − ‖Qᵀg‖² with `Qᵀg = Tᵀ(Xᵀg)`. After a LOCO
/// subtraction, or when the cohort is a subset of the residual-fit rows, y'
/// is not orthogonal to Q. q_y = Qᵀ y' is pack-constant, so
/// y'ᵀ(I − QQᵀ)g = Σgy − (Qᵀg)·q_y. sum_yy is already ‖y'‖² − ‖q_y‖².
#[inline]
fn qt_estimate(
    moments: &QtCarrierMoments,
    x_t_g: &[f64],
    pack: &QtPrecomputedPack,
) -> Option<(f64, f64)> {
    let (qtg_norm_sq, qtg_dot_qy) = pack.transform.norm_sq_and_dot(x_t_g, &pack.q_y);
    let s_gg = moments.sum_gg - qtg_norm_sq;
    if genotype_in_covariate_span(s_gg, moments.sum_gg) {
        return None;
    }
    let s_gy = moments.sum_gy - qtg_dot_qy;
    let beta = (s_gy / s_gg) * pack.residual_scale;
    let rss = (pack.sum_yy - s_gy * s_gy / s_gg).max(0.0);
    // The fitted model is `y ~ Q + g`. Rank is the column count of Q,
    // including the intercept, and g is one more parameter. Residual df is
    // n − rank − 1, which is n − K − 2 when K is the covariate count
    // excluding the intercept.
    let df = moments.n as f64 - pack.transform.rank() as f64 - 1.0;
    if df < 1.0 {
        return None;
    }
    let se = (rss / (df * s_gg)).sqrt() * pack.residual_scale;
    Some((beta, se))
}

/// Wald inference for a quantitative row. `chi_square` is `z²` in f64, before
/// the f32 cast of `beta` and `se`, and only when `se` is large enough for the
/// normal tail to be the headline p-value.
#[inline]
fn qt_wald(beta: f64, se: f64) -> (f64, Option<f64>) {
    if se > 1e-12 {
        let z = (beta / se).abs();
        let p_value = libm::erfc(z / std::f64::consts::SQRT_2).clamp(1e-308, 1.0);
        (p_value, Some(z * z))
    } else {
        (1.0, None)
    }
}

thread_local! {
    static QT_KERNEL_SCRATCH: RefCell<QtKernelScratch> = RefCell::new(QtKernelScratch::default());
}

/// Per-thread buffers of the group kernel.
#[derive(Default)]
struct QtKernelScratch {
    harmonization: super::shared::PairBitmapScratch,
    walk: GroupWalk,
    x_t_g: Vec<f64>,
}

/// Scores every trait of `groups` on `variant`: one harmonization, then one
/// carrier walk per group. A coding mismatch is recorded against the first
/// trait and fails the fold, as the first trait of a per-trait scan did.
#[allow(clippy::too_many_arguments)]
pub(super) fn process_qt_variant(
    processor: &VectorizedBatchProcessor,
    variant: &ETXRoaringGenotype,
    groups: &QtTraitGroups,
    covariates: RowsByMaster<'_>,
    sample_set_id_arc: &Arc<str>,
    acc_results: &mut Vec<AssociationResult>,
    acc_stats: &mut RowEffectiveMacFilterStats,
    complement_scope: super::shared::ComplementScope<'_>,
) -> Result<(), String> {
    let Some(first_phenotype) = groups.first_phenotype() else {
        return Ok(());
    };
    QT_KERNEL_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let QtKernelScratch {
            harmonization,
            walk,
            x_t_g,
        } = &mut *scratch;
        let scored = super::shared::harmonized_genotype_within(
            variant,
            groups.coding(),
            complement_scope,
            harmonization,
        )
        .map_err(|mismatch| {
            let chromosome = match processor.variant_chromosome(&variant.variant_id) {
                Ok(chromosome) => chromosome,
                Err(err) => return err,
            };
            processor.record_variant_coding_mismatch(
                sample_set_id_arc.as_ref(),
                first_phenotype,
                &chromosome,
                &mismatch,
            );
            mismatch.to_string()
        })?;
        let classes = GenotypeClasses::new(scored);
        for group in groups.iter() {
            walk.run(group, &classes, covariates);
            score_group(
                processor,
                variant,
                group,
                walk,
                x_t_g,
                sample_set_id_arc,
                acc_results,
                acc_stats,
            );
        }
        Ok(())
    })
}

/// One row per trait of `group` that clears the sample floor, the effective
/// MAC gate and the covariate-span check, from the sums of `walk`.
#[allow(clippy::too_many_arguments)]
fn score_group(
    processor: &VectorizedBatchProcessor,
    variant: &ETXRoaringGenotype,
    group: &QtTraitGroup,
    walk: &GroupWalk,
    x_t_g: &mut Vec<f64>,
    sample_set_id_arc: &Arc<str>,
    acc_results: &mut Vec<AssociationResult>,
    acc_stats: &mut RowEffectiveMacFilterStats,
) {
    let min_qt_samples = u32::try_from(processor.config.min_qt_samples).unwrap_or(u32::MAX);
    for (i, pack) in group.packs().iter().enumerate() {
        let cohort_n = pack.cohort.count();
        let carriers = walk.carriers(i, cohort_n);
        let counts = carriers.counts();
        // `n` is the called count inside the cohort. The cohort cardinality
        // can clear the floor while missing genotypes drop this variant
        // below it. That miss writes no row and no ledger record.
        let n = cohort_n - counts.missing;
        if n == 0 || n < min_qt_samples {
            continue;
        }
        let n_ref_hom = n.saturating_sub(counts.hom + counts.het);
        let Some(table) = qt_gated_table(
            processor,
            &pack.cohort,
            QtRowCounts {
                n,
                n_alt_alleles: counts.hom.saturating_mul(2).saturating_add(counts.het),
                n_ref_alleles: n_ref_hom.saturating_mul(2).saturating_add(counts.het),
                min_cell_count: n_ref_hom.min(counts.het).min(counts.hom),
            },
            acc_stats,
        ) else {
            continue;
        };
        let moments = carriers.moments(x_t_g);
        let Some((beta, se)) = qt_estimate(&moments, x_t_g, pack) else {
            continue;
        };
        acc_results.push(qt_association_row(
            processor,
            variant,
            pack,
            sample_set_id_arc,
            table,
            (beta, se),
        ));
    }
}

/// Called-genotype counts that seed a QT row's contingency table.
struct QtRowCounts {
    n: u32,
    n_alt_alleles: u32,
    n_ref_alleles: u32,
    min_cell_count: u32,
}

/// The row's table, or `None` when the effective-MAC gate drops it.
#[inline]
fn qt_gated_table(
    processor: &VectorizedBatchProcessor,
    cohort: &PhenotypeEligibleCohort,
    counts: QtRowCounts,
    acc_stats: &mut RowEffectiveMacFilterStats,
) -> Option<BinaryContingencyTable> {
    let mut table = BinaryContingencyTable::for_row(
        &BinaryAlleleCounts::ZERO,
        counts.n,
        cohort,
        &RegressionType::LinearRegression,
    );
    table.n_alt_alleles = counts.n_alt_alleles;
    table.n_ref_alleles = counts.n_ref_alleles;
    table.min_cell_count = counts.min_cell_count;
    super::shared::gate_row_effective_mac(
        table.minor_allele_count(),
        processor.config.min_effective_mac_filter,
        processor.config.max_effective_mac_filter,
        acc_stats,
    )
    .then_some(table)
}

/// The finalized row of a trait whose `(beta, se)` were estimated. QT stays
/// on stored ALT, so the row is never recoded.
#[inline]
fn qt_association_row(
    processor: &VectorizedBatchProcessor,
    variant: &ETXRoaringGenotype,
    pack: &QtPrecomputedPack,
    sample_set_id_arc: &Arc<str>,
    table: BinaryContingencyTable,
    (beta, se): (f64, f64),
) -> AssociationResult {
    let (p_value, chi_square) = qt_wald(beta, se);

    let identity = processor.get_variant_metadata(&variant.variant_id);

    let mut result = AssociationResult {
        variant_phenotype_pair: VariantPhenotypePair {
            variant_id: variant.variant_id.clone(),
            phenotype_id: processor.intern(&pack.phenotype_id),
        },
        sample_set_id: Arc::clone(sample_set_id_arc),
        chromosome: identity.chrom,
        position: identity.position,
        p_value,
        score_p_value: None,
        firth_p_value: None,
        spa_p_value: None,
        fe_p_value: None,
        error_details: None,
        error_kind: None,
        result_status: ResultStatus::Ok,
        score_beta: None,
        firth_beta: None,
        score_odds_ratio: None,
        firth_odds_ratio: None,
        contingency_odds_ratio: None,
        beta: Some(beta as f32),
        standard_error: Some(se as f32),
        chi_square,
        score_statistic: None,
        score_variance: None,
        regression_type: RegressionType::LinearRegression,
        table,
        forced_firth: None,
        forced_firth_attempted: None,
        genotype_recoded: Some(false),
        reoriented: false,
        fisher_route: None,
        alleles: identity.alleles,
    };
    // QT does not route through Fisher promotion. Finalize still runs
    // because it classifies the row. `genotype_recoded` is false, so the
    // reorient seam inside `AssociationResult::finalize_with_fisher_fallback`
    // does not negate beta or swap allele counts.
    result.finalize_with_fisher_fallback(processor.config.fisher);
    result
}

#[cfg(test)]
#[path = "quantitative_variant_oracle_tests.rs"]
mod oracle_tests;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use empiroar_core::genotype_orientation::VariantOrientation;

    use super::super::quantitative_fit::tests::qt_test_processor;
    use super::super::quantitative_fit::{
        compute_ancestry_specific_residuals, orthonormal_covariate_basis, QtCovariateTransform,
        QtMasterResponse,
    };
    use super::super::quantitative_group::{QtTraitFit, QtTraitGroupBuilder};
    use super::*;

    /// The emitted statistic is the f64 Wald z² that the headline p-value is
    /// computed from, not a square of the f32-cast beta and se.
    #[test]
    fn qt_row_chi_square_is_wald_z_squared() {
        let beta = 0.5_f64;
        let se = 0.1_f64;
        let (p_value, chi_square) = qt_wald(beta, se);
        let z = beta / se;
        let expected = z * z;
        assert_eq!(chi_square, Some(expected));
        let from_erfc = libm::erfc(z.abs() / std::f64::consts::SQRT_2).clamp(1e-308, 1.0);
        assert_eq!(p_value, from_erfc);

        let (_, degenerate) = qt_wald(1.0, 1e-13);
        assert_eq!(degenerate, None, "se <= 1e-12 has no Wald statistic");
    }

    #[test]
    fn single_pass_ols_matches_reference() {
        let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
        let ys = [10.0, 12.0, 14.0, 16.0, 18.0];
        let n = xs.len() as f64;

        let (mut sg, mut sy, mut sgg, mut sgy, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (&g, &y) in xs.iter().zip(&ys) {
            sg += g;
            sy += y;
            sgg += g * g;
            sgy += g * y;
            syy += y * y;
        }
        let mg = sg / n;
        let my = sy / n;
        let s_gg = sgg - n * mg * mg;
        let s_gy = sgy - n * mg * my;
        let s_yy = syy - n * my * my;

        let beta = s_gy / s_gg;
        let rss = (s_yy - s_gy * s_gy / s_gg).max(0.0);
        let se = (rss / ((n - 2.0) * s_gg)).sqrt();

        assert!((beta - 2.0).abs() < 1e-12);
        assert!(se < 1e-10);
        assert!(rss < 1e-10);
    }

    #[test]
    fn qt_accumulated_beta_matches_ols_on_harmonized_swapped_genotype() {
        use crate::eligible_cohort::PhenotypeEligibleCohort;
        use croaring::Bitmap;
        use empiroar_core::genetic_utils::ETXRoaringGenotype;

        let n = 4u32;
        let swapped = ETXRoaringGenotype::from_bitmaps(
            "chr1:2:A:G".to_string(),
            {
                let mut bm = Bitmap::new();
                bm.add(1);
                bm
            },
            {
                let mut bm = Bitmap::new();
                bm.add(0);
                bm
            },
            {
                let mut bm = Bitmap::new();
                bm.add(2);
                bm
            },
            VariantOrientation {
                encoded_allele_is_alt: false,
                encoded_allele_flip: false,
            },
        );
        let cohort = PhenotypeEligibleCohort::build(Bitmap::from_range(0..n), None, |_, _| {});
        let mut scratch = super::shared::PairBitmapScratch::default();
        let coding = empiroar_core::genotype_orientation::HarmonizationCoding::new(
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
            n,
        );
        let scored = super::shared::harmonized_genotype_within(
            &swapped,
            coding,
            super::shared::ComplementScope::Master {
                master_n_samples: n,
            },
            &mut scratch,
        )
        .expect("valid harmonization coding");
        let parquet_alt =
            empiroar_core::genotype_orientation::ParquetAltCoded::from_harmonized_genotype(scored);
        let mean = super::shared::compute_mean_genotype_from_counts(
            scored.encoded_homs.and_cardinality(cohort.mask()) as f64,
            scored.hets.and_cardinality(cohort.mask()) as f64,
            scored.missings.and_cardinality(cohort.mask()) as f64,
            f64::from(cohort.count()),
        );

        let expected_g: Vec<f64> = (0..n as u32)
            .map(|sample| {
                super::shared::resolve_genotype_from_parquet_alt(parquet_alt, sample, mean)
            })
            .collect();
        assert_eq!(expected_g, vec![0.0, 1.0, mean, 2.0]);

        // Phenotype perfectly linear in harmonized dosage: y = 2g.
        let y: Vec<f64> = expected_g.iter().map(|&g| 2.0 * g).collect();

        let sample_indices: Vec<usize> = (0..n as usize).collect();
        let (n_regression, sum_g, sum_y, sum_gg, sum_gy, _sum_yy) =
            accumulate_qt_sums_unrolled(parquet_alt, &sample_indices, &y, mean);
        assert_eq!(n_regression, n);

        let nf = n_regression as f64;
        let mean_g = sum_g / nf;
        let mean_y = sum_y / nf;
        let s_gg = sum_gg - nf * mean_g * mean_g;
        let s_gy = sum_gy - nf * mean_g * mean_y;
        let beta = s_gy / s_gg;

        assert!((beta - 2.0).abs() < 1e-10, "beta {beta} expected 2.0");
    }

    /// Carrier-only sums must match the dense per-sample scan when the cohort
    /// is a non-contiguous subset of the master index and the genotype bitmaps
    /// overlap. Precedence is hom-alt > het > missing, matching
    /// `resolve_alt_dosage_aligned`.
    #[test]
    fn carrier_only_qt_sums_match_dense_scan_on_gapped_overlapping_cohort() {
        use croaring::Bitmap;

        let n_master = 4_096u32;
        let mut cohort = Bitmap::new();
        for idx in (0..n_master).step_by(3) {
            cohort.add(idx);
        }
        for idx in (1..n_master).step_by(17) {
            cohort.add(idx);
        }
        let sample_indices: Vec<usize> = cohort.iter().map(|idx| idx as usize).collect();
        let y: Vec<f64> = sample_indices
            .iter()
            .enumerate()
            .map(|(local, &master)| ((master as f64) * 0.013).sin() + (local as f64) * 0.001 - 0.4)
            .collect();
        let mut adjusted_y_by_master = vec![f64::NAN; n_master as usize];
        for (&master, &value) in sample_indices.iter().zip(&y) {
            adjusted_y_by_master[master] = value;
        }

        let mut encoded_homs = Bitmap::new();
        let mut hets = Bitmap::new();
        let mut missings = Bitmap::new();
        for idx in 0..n_master {
            match idx % 11 {
                0 | 1 => encoded_homs.add(idx),
                2 | 3 | 4 => hets.add(idx),
                5 => missings.add(idx),
                _ => {}
            }
            // Overlaps: hom-alt wins over het and missing; het wins over missing.
            if idx % 29 == 0 {
                hets.add(idx);
                missings.add(idx);
            }
            if idx % 41 == 0 {
                encoded_homs.add(idx);
                hets.add(idx);
            }
            if idx % 53 == 0 {
                missings.add(idx);
            }
        }
        let orientation = VariantOrientation {
            encoded_allele_is_alt: true,
            encoded_allele_flip: false,
        };
        let variant = ETXRoaringGenotype::from_bitmaps(
            "chr21:1:A:G".to_string(),
            hets,
            encoded_homs,
            missings.clone(),
            orientation,
        );
        // No called carrier: the imputed mean is 0, so missing calls add
        // nothing to Σg, Σg² and Σgy and the walk may skip that class.
        let missing_only = ETXRoaringGenotype::from_bitmaps(
            "chr21:2:A:G".to_string(),
            Bitmap::new(),
            Bitmap::new(),
            missings,
            orientation,
        );
        for variant in [variant, missing_only] {
            let parquet_alt =
                empiroar_core::genotype_orientation::ParquetAltCoded::from_harmonized_genotype(
                    &variant,
                );
            let called: Vec<f64> = sample_indices
                .iter()
                .map(|&master| {
                    super::shared::resolve_genotype_from_parquet_alt(
                        parquet_alt,
                        master as u32,
                        f64::NAN,
                    )
                })
                .filter(|g| g.is_finite())
                .collect();
            let mean_genotype = called.iter().sum::<f64>() / called.len() as f64;
            let dense =
                accumulate_qt_sums_unrolled(parquet_alt, &sample_indices, &y, mean_genotype);
            let sparse = accumulate_qt_sums_from_carriers(&variant, &cohort, &adjusted_y_by_master);

            let names = ["n", "sum_g", "sum_y", "sum_gg", "sum_gy", "sum_yy"];
            let dense_vals = [dense.0 as f64, dense.1, dense.2, dense.3, dense.4, dense.5];
            let sparse_vals = [
                sparse.0 as f64,
                sparse.1,
                sparse.2,
                sparse.3,
                sparse.4,
                sparse.5,
            ];
            for (name, dense_value, sparse_value) in names
                .into_iter()
                .zip(dense_vals)
                .zip(sparse_vals)
                .map(|((n, d), s)| (n, d, s))
            {
                let scale = dense_value.abs().max(sparse_value.abs()).max(1.0);
                let rel = (dense_value - sparse_value).abs() / scale;
                assert!(
                    rel < 1e-9,
                    "mean={mean_genotype} {name}: dense={dense_value} sparse={sparse_value} rel={rel}"
                );
            }
            assert_eq!(sparse.0, dense.0, "mean={mean_genotype}");
        }
    }

    /// Carrier-sparse `Qᵀg` must match a dense projection of the scored
    /// genotype, including mean-imputed missing calls, and the slope must
    /// match OLS of the raw phenotype on `[1, x, g]`. The design is stored
    /// at master rows: filling it at local indices would still produce a
    /// finite basis, and a comparison against that basis would pass.
    #[test]
    fn carrier_qtg_matches_dense_projection_and_full_ols() {
        use croaring::Bitmap;

        let n_master = 48usize;
        let cohort_indices: Vec<usize> = (0..n_master).filter(|idx| idx % 5 != 0).collect();
        let mut cohort = Bitmap::new();
        for &idx in &cohort_indices {
            cohort.add(idx as u32);
        }
        let n = cohort_indices.len();
        let mut n_alt_hom = 0.0;
        let mut n_het = 0.0;
        let mut n_missing = 0.0;
        for &master in &cohort_indices {
            match master % 4 {
                0 => n_alt_hom += 1.0,
                1 => n_het += 1.0,
                2 => n_missing += 1.0,
                _ => {}
            }
        }
        let mean_genotype =
            super::shared::compute_mean_genotype_from_counts(n_alt_hom, n_het, n_missing, n as f64);
        let mut design = Array2::<f64>::zeros((n_master, 2));
        let mut y = vec![0.0; n];
        let mut dosages = vec![0.0; n_master];
        let mut encoded_homs = Bitmap::new();
        let mut hets = Bitmap::new();
        let mut missings = Bitmap::new();
        for (local, &master) in cohort_indices.iter().enumerate() {
            let ancestry = (master as f64) / n_master as f64;
            design[[master, 0]] = 1.0;
            design[[master, 1]] = ancestry;
            let dosage = match master % 4 {
                0 => {
                    encoded_homs.add(master as u32);
                    2.0
                }
                1 => {
                    hets.add(master as u32);
                    1.0
                }
                2 => {
                    missings.add(master as u32);
                    mean_genotype
                }
                _ => 0.0,
            };
            dosages[master] = dosage;
            // Dosage tracks ancestry, so phenotype-only residualization
            // attenuates the slope. A wrong local-index design would not.
            y[local] = 0.15 * dosage + 4.0 * ancestry + (local % 3) as f64 * 0.2;
        }
        let fit = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &design,
            &y,
            &cohort_indices,
            "qt",
            "pop",
        )
        .expect("structured residual fit");
        assert_eq!(fit.transform.rank(), 2, "intercept and one covariate");

        let mut adjusted_y_by_master = vec![f64::NAN; n_master];
        for (local, &master) in cohort_indices.iter().enumerate() {
            adjusted_y_by_master[master] = fit.values[local];
        }

        let mut x_t_g = Vec::new();
        let moments = carrier_moments(
            &bare_group(&cohort, &adjusted_y_by_master),
            (&encoded_homs, &hets, &missings),
            covariate_rows(&design),
            &mut x_t_g,
        );
        let sparse_qtg = fit.transform.apply_for_test(&x_t_g);

        let basis = fit.transform.basis_on(&design, &cohort_indices);
        let mut dense_qtg = [0.0; 2];
        for (local, &master) in cohort_indices.iter().enumerate() {
            dense_qtg[0] += dosages[master] * basis[[local, 0]];
            dense_qtg[1] += dosages[master] * basis[[local, 1]];
        }
        for col in 0..2 {
            let scale = dense_qtg[col].abs().max(1.0);
            assert!(
                (sparse_qtg[col] - dense_qtg[col]).abs() / scale < 1e-9,
                "Qᵀg[{col}] sparse={} dense={}",
                sparse_qtg[col],
                dense_qtg[col]
            );
        }

        let qtg_norm_sq = dense_qtg.iter().map(|value| value * value).sum::<f64>();
        let beta = moments.sum_gy / (moments.sum_gg - qtg_norm_sq);
        let reported = beta * fit.scale;

        // Independent normal equations on the raw phenotype. This does not
        // reuse `fit.transform`, so a consistently wrong basis fails here.
        let mut xtx = [[0.0; 3]; 3];
        let mut xty = [0.0; 3];
        for (local, &master) in cohort_indices.iter().enumerate() {
            let row = [1.0, design[[master, 1]], dosages[master]];
            for i in 0..3 {
                xty[i] += row[i] * y[local];
                for j in 0..3 {
                    xtx[i][j] += row[i] * row[j];
                }
            }
        }
        let ols = solve_3x3(xtx, xty);
        assert!(
            (reported - ols[2]).abs() < 1e-8,
            "reported beta {reported} raw OLS {}",
            ols[2]
        );

        // Residual df of `y ~ 1 + x + g` is n − 3, which is n − rank − 1
        // when rank includes the intercept. n − rank is the wrong count.
        let rss = {
            let mut acc = 0.0;
            for (local, &master) in cohort_indices.iter().enumerate() {
                let fitted = ols[0] + ols[1] * design[[master, 1]] + ols[2] * dosages[master];
                let err = y[local] - fitted;
                acc += err * err;
            }
            acc
        };
        let nf = cohort_indices.len() as f64;
        let g_resid_ss = {
            let mut mean_g = 0.0;
            let mut mean_x = 0.0;
            for &master in &cohort_indices {
                mean_g += dosages[master];
                mean_x += design[[master, 1]];
            }
            mean_g /= nf;
            mean_x /= nf;
            // Residual sum of squares of g on [1, x], matching s_gg.
            let mut sxx = 0.0;
            let mut sxg = 0.0;
            let mut sgg = 0.0;
            for &master in &cohort_indices {
                let x = design[[master, 1]] - mean_x;
                let g = dosages[master] - mean_g;
                sxx += x * x;
                sxg += x * g;
                sgg += g * g;
            }
            sgg - sxg * sxg / sxx
        };
        let df = nf - 3.0;
        let expected_se = (rss / (df * g_resid_ss)).sqrt();
        let wrong_se = (rss / ((nf - 2.0) * g_resid_ss)).sqrt();
        assert!(
            (expected_se - wrong_se).abs() / expected_se > 0.005,
            "df n-3 se {expected_se} and df n-2 se {wrong_se} must differ"
        );
        // The emitted SE uses the production df. A hand-computed SE with the
        // same df would pass if that formula were wrong.
        let processor =
            floor_ten_processor(n_master, Arc::new(crate::error_ledger::NoOpGwasRecorder));
        let pack = pack_on(&design, adjusted_y_by_master, fit.transform, fit.scale);
        let mut variant = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        for &master in &cohort_indices {
            match master % 4 {
                0 => variant.encoded_homs.add(master as u32),
                1 => variant.hets.add(master as u32),
                2 => variant.missings.add(master as u32),
                _ => {}
            }
        }
        install_pack_alleles(&processor, &variant.variant_id, "A", "G");
        let mut results = Vec::new();
        let mut stats = RowEffectiveMacFilterStats::default();
        process_qt_variant(
            &processor,
            &variant,
            &solo(pack),
            covariate_rows(&design),
            &std::sync::Arc::from("pop"),
            &mut results,
            &mut stats,
            super::shared::ComplementScope::Master {
                master_n_samples: n_master as u32,
            },
        )
        .expect("variant scored");
        assert_eq!(results.len(), 1, "structured pack must emit one row");
        let emitted_se = f64::from(results[0].standard_error.expect("se"));
        assert!(
            (emitted_se - expected_se).abs() < 1e-5,
            "emitted se {emitted_se} OLS se {expected_se} (df n-rank-1)"
        );
        assert!(
            (emitted_se - wrong_se).abs() > 1e-4,
            "emitted se {emitted_se} matched the n-rank formula {wrong_se}"
        );
    }

    /// A LOCO offset correlated with the covariate, plus a cohort that drops
    /// fit rows, leaves `Qᵀ y' ≠ 0` and a non-orthonormal retained basis.
    /// The reported slope must still match OLS of the offset-adjusted
    /// phenotype on `[1, x, g]` inside the surviving cohort.
    #[test]
    fn loco_offset_and_cohort_subset_match_dense_ols() {
        use croaring::Bitmap;

        let n_master = 40usize;
        let fit_indices: Vec<usize> = (0..n_master).collect();
        let mut design = Array2::<f64>::zeros((n_master, 2));
        let mut phenotype = vec![0.0; n_master];
        let mut offsets = vec![0.0; n_master];
        for master in 0..n_master {
            let ancestry = (master as f64) / n_master as f64 - 0.5;
            design[[master, 0]] = 1.0;
            design[[master, 1]] = ancestry;
            let dosage = if master % 3 == 0 {
                2.0
            } else if master % 3 == 1 {
                1.0
            } else {
                0.0
            };
            // Period 7 is coprime to dosage (3) and the cohort drop (5), so
            // this term is outside [1, ancestry, g] and RSS stays off zero.
            let noise = ((master % 7) as f64) - 3.0;
            phenotype[master] = 0.4 * dosage + 1.5 * ancestry + 0.15 * noise;
            // Non-zero mean, and correlated with the covariate. Subtracting
            // this after residualization is the LOCO case the kernel must
            // handle, since it treats the residual as already orthogonal.
            offsets[master] = 1.5 + 0.8 * ancestry;
        }
        let fit = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &design,
            &phenotype,
            &fit_indices,
            "qt",
            "pop",
        )
        .expect("full-cohort residual fit");

        // Drop every fifth master index after the fit, the way a finite-LOCO
        // filter removes rows the basis was built on.
        let residuals = Array1::from_vec(fit.values.to_vec());
        // `from_cohort` reads residuals by master index. The fit above used
        // every master row, so local order is master order.
        assert_eq!(residuals.len(), n_master);
        let mut qt_present = Bitmap::new();
        for master in 0..n_master {
            if master % 5 != 0 {
                qt_present.add(master as u32);
            }
        }
        let sample_filter = empiroar_identity::sample_utils::SampleFilterBuilder::from_sample_count(
            n_master as u32,
        );
        let eligible = super::super::super::PhenotypeEligibleCohort::for_quantitative(
            &sample_filter,
            &qt_present,
            None,
            |_, _| {},
        );
        let residual = super::super::super::QtAncestryResidual {
            residuals,
            residual_scale: fit.scale,
            covariate_transform: Arc::new(fit.transform),
            fit_rows: fit_indices.clone(),
            qt_present: qt_present.clone(),
        };
        let response = QtMasterResponse::from_cohort(&eligible, &residual, Some(&offsets), &design)
            .expect("subset cohort rebuilds its basis");
        assert!(!Arc::ptr_eq(
            &response.transform,
            &residual.covariate_transform
        ));

        let mut encoded_homs = Bitmap::new();
        let mut hets = Bitmap::new();
        let mut dosages = vec![0.0; n_master];
        for master in 0..n_master {
            if master % 5 == 0 {
                continue;
            }
            match master % 3 {
                0 => {
                    encoded_homs.add(master as u32);
                    dosages[master] = 2.0;
                }
                1 => {
                    hets.add(master as u32);
                    dosages[master] = 1.0;
                }
                _ => {}
            }
        }
        let mut x_t_g = Vec::new();
        let moments = carrier_moments(
            &bare_group(eligible.mask(), &response.adjusted_y_by_master),
            (&encoded_homs, &hets, &Bitmap::new()),
            covariate_rows(&design),
            &mut x_t_g,
        );
        let q_y_norm: f64 = response.q_y.iter().map(|value| value.abs()).sum();
        assert!(
            q_y_norm > 1e-6,
            "LOCO-adjusted response must not stay orthogonal to Q, |q_y|={q_y_norm}"
        );
        let df = moments.n as f64 - response.transform.rank() as f64 - 1.0;
        let adjusted_y_by_master = response.adjusted_y_by_master.clone();
        let group = pack_from_response(response, eligible, 1.0);
        let (beta, se) = qt_estimate(&moments, &x_t_g, &group.packs()[0]).expect("estimable");

        // Dense OLS of y' ~ 1 + x + g on the surviving rows, in the original
        // phenotype units the kernel reports after multiplying by scale.
        // Here the comparison is on the standardized residual scale, so the
        // dense design uses the same adjusted y' the pack stored.
        let survivors: Vec<usize> = (0..n_master).filter(|master| master % 5 != 0).collect();
        let n = survivors.len();
        // Covariate design only. Putting g in this basis would residualize
        // the genotype out of itself and make the dense slope undefined.
        let mut dense = Array2::<f64>::zeros((n, 2));
        let mut y_prime = Array1::<f64>::zeros(n);
        let mut g = Array1::<f64>::zeros(n);
        for (row, &master) in survivors.iter().enumerate() {
            dense[[row, 0]] = 1.0;
            dense[[row, 1]] = design[[master, 1]];
            g[row] = dosages[master];
            y_prime[row] = adjusted_y_by_master[master];
        }
        let (dense_basis, dense_factor) =
            orthonormal_covariate_basis(&dense).expect("dense OLS basis");
        assert_eq!(
            dense_factor,
            (dense.nrows().min(dense.ncols()), dense.ncols()),
            "rank comes from the thin R, not the n×k design"
        );
        let q_y = dense_basis.t().dot(&y_prime);
        let y_resid = &y_prime - &dense_basis.dot(&q_y);
        let q_g = dense_basis.t().dot(&g);
        let g_resid = &g - &dense_basis.dot(&q_g);
        let dense_gg = g_resid.dot(&g_resid);
        let dense_gy = g_resid.dot(&y_resid);
        let dense_beta = dense_gy / dense_gg;
        let dense_rss = (y_resid.dot(&y_resid) - dense_gy * dense_gy / dense_gg).max(0.0);
        let dense_se = (dense_rss / (df * dense_gg)).sqrt();
        assert!(
            (beta - dense_beta).abs() < 1e-8,
            "LOCO subset beta {beta} dense OLS {dense_beta}"
        );
        // Relative when the reference is a real SE. An absolute floor only
        // covers numerical zero, so a kernel that always emits 0 still fails.
        let assert_se_close = |got: f64, expected: f64, label: &str| {
            let numerical_zero = 1e-8;
            if expected.abs() > numerical_zero {
                let rel = (got - expected).abs() / expected.abs();
                assert!(
                    rel < 1e-6,
                    "{label} se {got} reference {expected} relative {rel}"
                );
            } else {
                assert!(
                    got.abs() < numerical_zero,
                    "{label} se {got} reference {expected} (numerical zero)"
                );
            }
        };
        assert!(
            dense_se > 1e-2,
            "dense OLS se {dense_se} must stay away from zero"
        );
        assert_se_close(se, dense_se, "LOCO subset");

        // The comparison above shares the pack's adjusted response. An
        // omitted residual scale, or a slope fit to the standardized
        // residual instead of `y - offset`, still passes it. The reported
        // units are the raw phenotype, so this reference is built from the
        // raw arrays and does not call the kernel's basis helper.
        assert!(
            (fit.scale - 1.0).abs() > 0.1,
            "scale {} must not be 1, or an omitted rescale passes",
            fit.scale
        );
        let mut xtx = [[0.0; 3]; 3];
        let mut xty = [0.0; 3];
        let mut y_raw = Vec::with_capacity(n);
        for &master in &survivors {
            let row = [1.0, design[[master, 1]], dosages[master]];
            let y_offset = phenotype[master] - offsets[master];
            y_raw.push(y_offset);
            for i in 0..3 {
                xty[i] += row[i] * y_offset;
                for j in 0..3 {
                    xtx[i][j] += row[i] * row[j];
                }
            }
        }
        let ols = solve_3x3(xtx, xty);
        let reported = beta * fit.scale;
        assert!(
            (reported - ols[2]).abs() < 1e-6,
            "scaled beta {reported} raw y-offset OLS {}",
            ols[2]
        );
        let mut rss_raw = 0.0;
        for (row_idx, &master) in survivors.iter().enumerate() {
            let fitted = ols[0] + ols[1] * design[[master, 1]] + ols[2] * dosages[master];
            let err = y_raw[row_idx] - fitted;
            rss_raw += err * err;
        }
        let se_raw = (rss_raw / (df * dense_gg)).sqrt();
        let reported_se = se * fit.scale;
        assert!(
            se_raw > 1e-2,
            "raw OLS se {se_raw} must stay away from zero"
        );
        assert_se_close(reported_se, se_raw, "scaled");
    }

    /// Two traits with disjoint missing samples must each project on their
    /// own cohort basis. Sharing one basis across both missingness patterns
    /// moves the second slope.
    #[test]
    fn two_traits_with_different_missingness_match_their_own_ols() {
        let n_master = 36usize;
        let mut design = Array2::<f64>::zeros((n_master, 2));
        let mut dosages = vec![0.0; n_master];
        for master in 0..n_master {
            design[[master, 0]] = 1.0;
            design[[master, 1]] = (master as f64) / n_master as f64 - 0.5;
            dosages[master] = match master % 3 {
                0 => 2.0,
                1 => 1.0,
                _ => 0.0,
            };
        }
        let present_a: Vec<usize> = (0..n_master).filter(|idx| idx % 4 != 0).collect();
        let present_b: Vec<usize> = (0..n_master).filter(|idx| idx % 4 != 1).collect();
        assert_ne!(present_a, present_b);

        let slope_for = |present: &[usize], planted: f64| -> f64 {
            let y: Vec<f64> = present
                .iter()
                .map(|&master| {
                    planted * dosages[master]
                        + 1.7 * design[[master, 1]]
                        + (master % 5) as f64 * 0.02
                })
                .collect();
            let fit = compute_ancestry_specific_residuals(
                &qt_test_processor(false),
                &design,
                &y,
                present,
                "qt",
                "pop",
            )
            .expect("trait residual fit");
            let mut adjusted = vec![f64::NAN; n_master];
            for (local, &master) in present.iter().enumerate() {
                adjusted[master] = fit.values[local];
            }
            let mut cohort = croaring::Bitmap::new();
            let mut encoded_homs = croaring::Bitmap::new();
            let mut hets = croaring::Bitmap::new();
            for &master in present {
                cohort.add(master as u32);
                if dosages[master] == 2.0 {
                    encoded_homs.add(master as u32);
                } else if dosages[master] == 1.0 {
                    hets.add(master as u32);
                }
            }
            let mut x_t_g = Vec::new();
            let moments = carrier_moments(
                &bare_group(&cohort, &adjusted),
                (&encoded_homs, &hets, &croaring::Bitmap::new()),
                covariate_rows(&design),
                &mut x_t_g,
            );
            let qtg_norm_sq: f64 = fit
                .transform
                .apply_for_test(&x_t_g)
                .iter()
                .map(|v| v * v)
                .sum();
            (moments.sum_gy / (moments.sum_gg - qtg_norm_sq)) * fit.scale
        };

        for (present, planted) in [(&present_a, 0.55), (&present_b, -0.35)] {
            let reported = slope_for(present, planted);
            let mut xtx = [[0.0; 3]; 3];
            let mut xty = [0.0; 3];
            for &master in present {
                let row = [1.0, design[[master, 1]], dosages[master]];
                let phenotype = planted * dosages[master]
                    + 1.7 * design[[master, 1]]
                    + (master % 5) as f64 * 0.02;
                for i in 0..3 {
                    xty[i] += row[i] * phenotype;
                    for j in 0..3 {
                        xtx[i][j] += row[i] * row[j];
                    }
                }
            }
            let ols = solve_3x3(xtx, xty);
            assert!(
                (reported - ols[2]).abs() < 1e-8,
                "trait slope {reported} own OLS {}",
                ols[2]
            );
            // The other trait's rows are a different covariate space. Solving
            // this trait's normal equations on those rows must miss.
            let mut wrong_xtx = [[0.0; 3]; 3];
            let mut wrong_xty = [0.0; 3];
            let other = if present == &present_a {
                &present_b
            } else {
                &present_a
            };
            for &master in other {
                let row = [1.0, design[[master, 1]], dosages[master]];
                let phenotype = planted * dosages[master]
                    + 1.7 * design[[master, 1]]
                    + (master % 5) as f64 * 0.02;
                for i in 0..3 {
                    wrong_xty[i] += row[i] * phenotype;
                    for j in 0..3 {
                        wrong_xtx[i][j] += row[i] * row[j];
                    }
                }
            }
            let wrong = solve_3x3(wrong_xtx, wrong_xty);
            assert!(
                (reported - wrong[2]).abs() > 1e-4,
                "trait slope {reported} matched the other missingness pattern {}",
                wrong[2]
            );
        }
    }

    pub(super) fn covariate_rows(design: &Array2<f64>) -> RowsByMaster<'_> {
        RowsByMaster::new(design, design.nrows()).expect("one row per master sample")
    }

    /// `group` as the only group of its phenotype set, on standard coding.
    pub(super) fn solo(group: QtTraitGroup) -> QtTraitGroups {
        let coding = HarmonizationCoding::new(
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
            group.membership().len() as u32,
        );
        QtTraitGroups::new("trait".to_string(), coding, vec![group])
    }

    /// A group over `fits`, in order.
    fn group_of_fits(fits: Vec<QtTraitFit>) -> QtTraitGroup {
        let mut builder = QtTraitGroupBuilder::new(fits[0].y_by_master.len(), fits.len());
        for fit in fits {
            builder.push(fit);
        }
        builder.finish()
    }

    fn fit_from_response(
        response: QtMasterResponse,
        cohort: super::super::super::PhenotypeEligibleCohort,
        residual_scale: f64,
    ) -> QtTraitFit {
        QtTraitFit {
            pack: QtPrecomputedPack {
                phenotype_id: "trait".to_string(),
                cohort,
                sum_yy: response.sum_yy,
                q_y: response.q_y,
                transform: response.transform,
                residual_scale,
            },
            y_by_master: response.adjusted_y_by_master,
        }
    }

    /// A one-trait group holding the production pack of `response`.
    pub(super) fn pack_from_response(
        response: QtMasterResponse,
        cohort: super::super::super::PhenotypeEligibleCohort,
        residual_scale: f64,
    ) -> QtTraitGroup {
        group_of_fits(vec![fit_from_response(response, cohort, residual_scale)])
    }

    /// The production fit for `y_by_master`, whose finite entries are both
    /// the fit rows of `transform` and the cohort.
    fn fit_on(
        design: &Array2<f64>,
        y_by_master: Vec<f64>,
        transform: QtCovariateTransform,
        residual_scale: f64,
    ) -> QtTraitFit {
        use croaring::Bitmap;
        let fit_rows: Vec<usize> = (0..y_by_master.len())
            .filter(|&master| y_by_master[master].is_finite())
            .collect();
        let qt_present: Bitmap = fit_rows.iter().map(|&master| master as u32).collect();
        let cohort = super::super::super::PhenotypeEligibleCohort::for_quantitative(
            &empiroar_identity::sample_utils::SampleFilterBuilder::from_sample_count(
                y_by_master.len() as u32,
            ),
            &qt_present,
            None,
            |_, _| {},
        );
        let residual = super::super::super::QtAncestryResidual {
            residuals: Array1::from_vec(y_by_master),
            residual_scale,
            covariate_transform: Arc::new(transform),
            fit_rows,
            qt_present,
        };
        let response = QtMasterResponse::from_cohort(&cohort, &residual, None, design)
            .expect("test pack response");
        fit_from_response(response, cohort, residual_scale)
    }

    /// [`fit_on`] with a transform fit on every finite row of `design`.
    fn fitted_fit(design: &Array2<f64>, y_by_master: Vec<f64>, residual_scale: f64) -> QtTraitFit {
        let rows: Vec<usize> = (0..y_by_master.len())
            .filter(|&master| y_by_master[master].is_finite())
            .collect();
        let columns: Vec<usize> = (0..design.ncols()).collect();
        let transform =
            QtCovariateTransform::fit_for_test(design, &rows, &columns).expect("test transform");
        fit_on(design, y_by_master, transform, residual_scale)
    }

    fn pack_on(
        design: &Array2<f64>,
        y_by_master: Vec<f64>,
        transform: QtCovariateTransform,
        residual_scale: f64,
    ) -> QtTraitGroup {
        group_of_fits(vec![fit_on(design, y_by_master, transform, residual_scale)])
    }

    fn fitted_pack(
        design: &Array2<f64>,
        y_by_master: Vec<f64>,
        residual_scale: f64,
    ) -> QtTraitGroup {
        group_of_fits(vec![fitted_fit(design, y_by_master, residual_scale)])
    }

    fn install_pack_alleles(
        processor: &super::super::super::VectorizedBatchProcessor,
        variant_id: &str,
        reference: &str,
        alternate: &str,
    ) {
        use crate::string_interner::StringInterner;
        use crate::vectorized_batch_processor::variant_identity::VariantIdentity;
        use empiroar_core::variant_alleles::VariantAlleles;
        use empiroar_genotype_io::genetic_entity_repo::DecodedVariantIdentity;

        let interner = StringInterner::new();
        let decoded = DecodedVariantIdentity {
            chrom: "chr1".to_string(),
            position: 100,
            alleles: Some(Arc::new(VariantAlleles::new(
                Arc::from(reference),
                Arc::from(alternate),
            ))),
        };
        let identity = VariantIdentity::from_decoded(&decoded, &interner);
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(variant_id.to_string(), identity);
        processor.set_variant_metadata(Arc::new(metadata));
    }

    /// A processor over `n` samples with a quantitative floor of 10.
    fn floor_ten_processor(
        n: usize,
        recorder: Arc<crate::entities::GwasErrorRecorder>,
    ) -> VectorizedBatchProcessor {
        let mut config = super::super::super::VectorizedBatchConfig {
            min_qt_samples: 10,
            ..Default::default()
        };
        config.set_min_cell_count_threshold(1);
        super::super::super::VectorizedBatchProcessorBuilder::new(
            (0..n).map(|i| format!("s{i}")).collect(),
            config,
            recorder,
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor")
    }

    /// An intercept and two covariates on `n` samples.
    fn three_column_design(n: usize) -> Array2<f64> {
        let mut design = Array2::<f64>::ones((n, 3));
        for i in 0..n {
            design[[i, 1]] = (i as f64) / n as f64 - 0.5;
            design[[i, 2]] = ((i * 7) % 11) as f64 * 0.1;
        }
        design
    }

    /// Scores `variant` once over `groups`, on standard coding: the outcome
    /// and the rows emitted.
    fn score_groups(
        processor: &VectorizedBatchProcessor,
        variant: &ETXRoaringGenotype,
        groups: Vec<QtTraitGroup>,
        design: &Array2<f64>,
    ) -> (Result<(), String>, Vec<AssociationResult>) {
        let n = design.nrows() as u32;
        let coding = HarmonizationCoding::new(
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
            n,
        );
        let mut rows = Vec::new();
        let outcome = process_qt_variant(
            processor,
            variant,
            &QtTraitGroups::new("set".to_string(), coding, groups),
            covariate_rows(design),
            &Arc::from("pop"),
            &mut rows,
            &mut RowEffectiveMacFilterStats::default(),
            super::shared::ComplementScope::Master {
                master_n_samples: n,
            },
        );
        (outcome, rows)
    }

    /// Each trait of a multi-trait group scores as it does alone, with cohorts
    /// that overlap unevenly and genotype calls missing inside only some of
    /// them: the same table, f32 beta and SE within 1e-6 and f64 p-value and
    /// chi-square within 1e-9, relative. A trait whose cohort is its group's
    /// union subtracts no carriers, so its row is bitwise equal. A groupmate
    /// that the sample floor drops emits nothing and moves no other row.
    #[test]
    fn a_trait_in_a_group_scores_as_it_does_alone() {
        let n = 90usize;
        let processor = floor_ten_processor(n, Arc::new(crate::error_ledger::NoOpGwasRecorder));
        let design = three_column_design(n);
        // t3's 11 samples hold two missing calls, which leave 9 called.
        let in_cohort = |t: usize, i: usize| match t {
            0 => true,
            1 => !i.is_multiple_of(5),
            2 => !i.is_multiple_of(3),
            _ => i < 11,
        };
        let fits = |ids: &[usize]| -> Vec<QtTraitFit> {
            ids.iter()
                .map(|&t| {
                    let y = (0..n)
                        .map(|i| {
                            if in_cohort(t, i) {
                                0.2 * design[[i, 1]] + ((i * (t + 3)) % 13) as f64 * 0.05
                            } else {
                                f64::NAN
                            }
                        })
                        .collect();
                    let mut fit = fitted_fit(&design, y, 1.5);
                    fit.pack.phenotype_id = format!("t{t}");
                    fit
                })
                .collect()
        };
        let mut variant = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        for i in 0..n as u32 {
            match i % 7 {
                0 => variant.encoded_homs.add(i),
                1 | 2 => variant.hets.add(i),
                // Missing calls fall in different cohorts' skipped samples.
                3 => variant.missings.add(i),
                _ => {}
            }
        }
        install_pack_alleles(&processor, &variant.variant_id, "A", "G");
        let score = |layout: &[Vec<usize>]| {
            let groups = layout.iter().map(|ids| group_of_fits(fits(ids))).collect();
            let (outcome, rows) = score_groups(&processor, &variant, groups, &design);
            outcome.expect("variant scored");
            rows
        };
        let alone: HashMap<Arc<str>, AssociationResult> = (0..4)
            .flat_map(|t| score(&[vec![t]]))
            .map(|row| (row.variant_phenotype_pair.phenotype_id.clone(), row))
            .collect();
        assert_eq!(alone.len(), 3, "t3 falls below the floor");
        let bits = |row: &AssociationResult| {
            (
                row.beta.map(f32::to_bits),
                row.standard_error.map(f32::to_bits),
                row.p_value.to_bits(),
                row.chi_square.map(f64::to_bits),
            )
        };
        // One group of four, and groups of three and one whose members
        // interleave, so a trait is scored beside another group's walk and
        // the dropped trait leads a group.
        let layouts = [vec![vec![0, 1, 2, 3]], vec![vec![3, 0, 2], vec![1]]];
        for layout in layouts {
            let union_cohort: Vec<String> = layout
                .iter()
                .flat_map(|ids| {
                    ids.iter().copied().filter(move |&t| {
                        (0..n).all(|i| ids.iter().any(|&m| in_cohort(m, i)) == in_cohort(t, i))
                    })
                })
                .map(|t| format!("t{t}"))
                .collect();
            assert!(union_cohort.contains(&"t0".to_string()), "{layout:?}");
            let grouped = score(&layout);
            assert_eq!(grouped.len(), 3, "{layout:?}: t3 emits nothing");
            for row in &grouped {
                let id = &row.variant_phenotype_pair.phenotype_id;
                let single = &alone[id];
                assert_eq!(
                    format!("{:?}", row.table),
                    format!("{:?}", single.table),
                    "{layout:?} {id}: table"
                );
                if union_cohort.iter().any(|t| t.as_str() == id.as_ref()) {
                    assert_eq!(bits(row), bits(single), "{layout:?} {id}: bitwise");
                    continue;
                }
                for (name, a, b, tolerance) in [
                    (
                        "beta",
                        f64::from(row.beta.unwrap()),
                        f64::from(single.beta.unwrap()),
                        1e-6,
                    ),
                    (
                        "se",
                        f64::from(row.standard_error.unwrap()),
                        f64::from(single.standard_error.unwrap()),
                        1e-6,
                    ),
                    ("p_value", row.p_value, single.p_value, 1e-9),
                    (
                        "chi_square",
                        row.chi_square.unwrap(),
                        single.chi_square.unwrap(),
                        1e-9,
                    ),
                ] {
                    assert!(
                        (a - b).abs() <= tolerance * b.abs(),
                        "{layout:?} {id}: {name} {a} vs {b}"
                    );
                }
            }
        }
    }

    /// A variant is harmonized once for every group, so a coding mismatch
    /// fails it for all of them: one ledger record, against the first trait
    /// of the first group, and no row from any group.
    #[test]
    fn a_coding_mismatch_fails_every_group_with_one_record() {
        let n = 30usize;
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let processor = floor_ten_processor(n, ledger.clone());
        let design = three_column_design(n);
        let group = |id: &str| {
            let y = (0..n).map(|i| (i % 4) as f64 * 0.3).collect();
            let mut fit = fitted_fit(&design, y, 1.0);
            fit.pack.phenotype_id = id.to_string();
            group_of_fits(vec![fit])
        };
        let mut variant = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        for i in 0..n as u32 {
            if i % 3 == 0 {
                variant.hets.add(i);
            }
        }
        // A minor-allele flip on a dataset that is not minor-allele encoded.
        variant.set_encoded_allele_flip(true);
        install_pack_alleles(&processor, &variant.variant_id, "A", "G");

        let (outcome, rows) = score_groups(
            &processor,
            &variant,
            vec![group("first"), group("second")],
            &design,
        );

        assert!(outcome.is_err(), "the mismatch fails the variant");
        assert!(rows.is_empty());
        let summary = ledger.drain_into_summary();
        let mismatches: Vec<&str> = summary
            .failures
            .iter()
            .filter(|record| record.kind == crate::entities::GwasErrorKind::GenotypeCodingMismatch)
            .map(|record| record.work_unit.phenotype_id.as_ref())
            .collect();
        assert_eq!(mismatches, vec!["first"]);
    }

    /// Exercises the QT report path directly. Removing `* residual_scale` in
    /// `qt_estimate` makes this fail while the algebra-only
    /// tests above would still pass.
    #[test]
    fn process_qt_variant_applies_residual_scale() {
        use std::sync::Arc;

        let n_samples = 60u32;
        let processor = floor_ten_processor(
            n_samples as usize,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
        );

        let residual_scale = 40.0;
        // Already residualized on the intercept: mean zero, so Qᵀg does not
        // change the centered slope this test locks.
        let raw_y: Vec<f64> = (0..n_samples).map(|i| (i as f64) * 0.5).collect();
        let mean_y = raw_y.iter().sum::<f64>() / n_samples as f64;
        let adjusted_y_local: Vec<f64> = raw_y.iter().map(|y| y - mean_y).collect();

        let design = Array2::<f64>::ones((adjusted_y_local.len(), 1));
        let pack = fitted_pack(&design, adjusted_y_local.clone(), residual_scale);

        let mut variant = ETXRoaringGenotype::new("chr21:2000:A:G".to_string());
        for i in 0..n_samples {
            match i % 3 {
                1 => {
                    variant.hets.add(i);
                }
                2 => {
                    variant.encoded_homs.add(i);
                }
                _ => {}
            }
        }

        let genotypes: Vec<f64> = (0..n_samples).map(|i| (i % 3) as f64).collect();
        let beta_std = {
            let n = n_samples as f64;
            let (mut sg, mut sy, mut sgg, mut sgy) = (0.0, 0.0, 0.0, 0.0);
            for (&g, &y) in genotypes.iter().zip(&adjusted_y_local) {
                sg += g;
                sy += y;
                sgg += g * g;
                sgy += g * y;
            }
            let mg = sg / n;
            let my = sy / n;
            let s_gg = sgg - n * mg * mg;
            let s_gy = sgy - n * mg * my;
            s_gy / s_gg
        };

        let mut results = Vec::new();
        let mut stats = RowEffectiveMacFilterStats::default();
        let sample_set_id = Arc::from("all_samples");
        process_qt_variant(
            &processor,
            &variant,
            &solo(pack),
            covariate_rows(&design),
            &sample_set_id,
            &mut results,
            &mut stats,
            super::shared::ComplementScope::Master {
                master_n_samples: processor.master_sample_ids().len() as u32,
            },
        )
        .expect("variant scored");

        assert_eq!(results.len(), 1, "expected one QT association row");
        let reported = f64::from(results[0].beta.expect("beta"));
        let reported_se = f64::from(results[0].standard_error.expect("se"));

        assert!(
            (reported - beta_std * residual_scale).abs() < 1e-8,
            "reported beta must rescale unit-variance slope: reported={reported:.8} expected={:.8}",
            beta_std * residual_scale
        );
        assert!(
            (reported - beta_std).abs() > 1.0,
            "without rescale beta would be {beta_std:.8}, reported={reported:.8}"
        );

        let n = n_samples as f64;
        let (mut sg, mut sy, mut sgg, mut sgy, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (&g, &y) in genotypes.iter().zip(&adjusted_y_local) {
            sg += g;
            sy += y;
            sgg += g * g;
            sgy += g * y;
            syy += y * y;
        }
        let mg = sg / n;
        let my = sy / n;
        let s_gg = sgg - n * mg * mg;
        let s_gy = sgy - n * mg * my;
        let s_yy = syy - n * my * my;
        let rss = (s_yy - s_gy * s_gy / s_gg).max(0.0);
        let se_std = (rss / ((n - 2.0) * s_gg)).sqrt();
        assert!(
            (reported_se - se_std * residual_scale).abs() < 1e-5,
            "reported SE must rescale with sigma_resid: reported={reported_se:.8} expected={:.8}",
            se_std * residual_scale
        );
    }

    /// A nonzero pack `q_y` must move the reported slope. The scale test
    /// above stubs `q_y` to zero, so deleting the `(Qᵀg)·q_y` subtraction
    /// still passes it.
    #[test]
    fn process_qt_variant_subtracts_nonzero_q_y() {
        use std::sync::Arc;

        let n_samples = 40u32;
        let processor = floor_ten_processor(
            n_samples as usize,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
        );

        let n = n_samples as usize;
        let mut design = Array2::<f64>::ones((n, 2));
        let mut adjusted_y = vec![0.0; n];
        for i in 0..n {
            let ancestry = (i as f64) / n_samples as f64 - 0.5;
            design[[i, 1]] = ancestry;
            adjusted_y[i] = ancestry + (i % 3) as f64 * 0.1;
        }
        let residual_scale = 2.5;
        let pack = fitted_pack(&design, adjusted_y.clone(), residual_scale);
        assert!(
            pack.packs()[0]
                .q_y
                .iter()
                .map(|value| value.abs())
                .sum::<f64>()
                > 1e-6,
            "q_y must be nonzero or the subtraction is not exercised"
        );
        let mut variant = ETXRoaringGenotype::new("chr21:2000:A:G".to_string());
        let mut dosages = vec![0.0; n];
        for i in 0..n_samples {
            match i % 3 {
                1 => {
                    variant.hets.add(i);
                    dosages[i as usize] = 1.0;
                }
                2 => {
                    variant.encoded_homs.add(i);
                    dosages[i as usize] = 2.0;
                }
                _ => {}
            }
        }
        // Corrected: the OLS slope of y on [1, x, g]. Uncorrected: Σgy over
        // the residual SS of g on [1, x], the slope that ignores q_y.
        let mut xtx = [[0.0; 3]; 3];
        let mut xty = [0.0; 3];
        for i in 0..n {
            let row = [1.0, design[[i, 1]], dosages[i]];
            for a in 0..3 {
                xty[a] += row[a] * adjusted_y[i];
                for b in 0..3 {
                    xtx[a][b] += row[a] * row[b];
                }
            }
        }
        let corrected = solve_3x3(xtx, xty)[2] * residual_scale;
        let mean_x = design.column(1).sum() / n as f64;
        let mean_g = dosages.iter().sum::<f64>() / n as f64;
        let (mut sxx, mut sxg, mut sgg, mut sum_gy) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let x = design[[i, 1]] - mean_x;
            let g = dosages[i] - mean_g;
            sxx += x * x;
            sxg += x * g;
            sgg += g * g;
            sum_gy += dosages[i] * adjusted_y[i];
        }
        let uncorrected = sum_gy / (sgg - sxg * sxg / sxx) * residual_scale;
        assert!(
            (corrected - uncorrected).abs() > 1e-3,
            "q_y subtraction did not move the slope: {corrected} vs {uncorrected}"
        );

        let mut results = Vec::new();
        let mut stats = RowEffectiveMacFilterStats::default();
        process_qt_variant(
            &processor,
            &variant,
            &solo(pack),
            covariate_rows(&design),
            &Arc::from("all_samples"),
            &mut results,
            &mut stats,
            super::shared::ComplementScope::Master {
                master_n_samples: processor.master_sample_ids().len() as u32,
            },
        )
        .expect("variant scored");
        assert_eq!(results.len(), 1);
        let reported = f64::from(results[0].beta.expect("beta"));
        assert!(
            (reported - corrected).abs() < 1e-5,
            "reported {reported} corrected {corrected}"
        );
        assert!(
            (reported - uncorrected).abs() > 1e-3,
            "reported {reported} matched the slope that ignores q_y ({uncorrected})"
        );
    }

    /// An alt-major row stays on stored ALT. QT does not recode to the rare
    /// allele, so `genotype_recoded` is false and beta is +2 because y tracks
    /// stored-ALT dosage. A later edit that sign-flips this row reintroduces
    /// the stored-ALT orientation bug.
    #[test]
    fn process_qt_variant_keeps_alt_major_row_on_stored_alt() {
        use std::sync::Arc;

        let n_samples = 10u32;
        let mut config = super::super::super::VectorizedBatchConfig::default();
        config.min_qt_samples = 2;

        let master_sample_ids: Vec<String> = (0..n_samples).map(|i| format!("s{i}")).collect();
        let processor = super::super::super::VectorizedBatchProcessorBuilder::new(
            master_sample_ids,
            config,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor should build");
        install_pack_alleles(&processor, "chr1:100:A:G", "A", "G");

        // 7 alt-homs (parquet-ALT dosage 2), 3 ref-homs (dosage 0), no hets/missing.
        // Mean dosage is 1.4. QT fits stored ALT and does not recode.
        let mut variant = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        for i in 0..7u32 {
            variant.encoded_homs.add(i);
        }

        // y = 2 * g_alt, then centered. Centering is what the intercept
        // projection does, so the emitted ALT-oriented slope stays +2.
        let raw_y: Vec<f64> = (0..n_samples)
            .map(|i| if i < 7 { 4.0 } else { 0.0 })
            .collect();
        let mean_y = raw_y.iter().sum::<f64>() / n_samples as f64;
        let adjusted_y_local: Vec<f64> = raw_y.iter().map(|y| y - mean_y).collect();

        let design = Array2::<f64>::ones((adjusted_y_local.len(), 1));
        let pack = fitted_pack(&design, adjusted_y_local, 1.0);

        let mut results = Vec::new();
        let mut stats = RowEffectiveMacFilterStats::default();
        let sample_set_id = Arc::from("all_samples");
        process_qt_variant(
            &processor,
            &variant,
            &solo(pack),
            covariate_rows(&design),
            &sample_set_id,
            &mut results,
            &mut stats,
            super::shared::ComplementScope::Master {
                master_n_samples: processor.master_sample_ids().len() as u32,
            },
        )
        .expect("variant scored");

        assert_eq!(results.len(), 1, "expected one QT association row");
        let row = &results[0];

        assert_eq!(
            row.genotype_recoded,
            Some(false),
            "QT fits stored ALT and does not recode an alt-major row"
        );
        assert!(!row.reoriented);

        let beta = f64::from(row.beta.expect("beta"));
        assert!(
            (beta - 2.0).abs() < 1e-8,
            "emitted beta must be ALT-oriented (+2.0), got {beta}"
        );
        assert_eq!(
            row.effect_allele(),
            Some("G"),
            "the roar alt stays the effect allele"
        );
        assert_eq!(row.other_allele(), Some("A"));

        assert_eq!(
            row.table.n_alt_alleles, 14,
            "ALT-oriented n_alt_alleles must count the 7 alt-hom samples (14 alleles)"
        );
        assert_eq!(
            row.table.n_ref_alleles, 6,
            "ALT-oriented n_ref_alleles must count the 3 ref-hom samples (6 alleles)"
        );

        assert_eq!(
            row.contingency_odds_ratio, None,
            "QT contingency cells are case/control-agnostic (all zero), so odds_ratio() \
             stays None even after the allele-count swap"
        );

        let beta_before_second_finalize = row.beta;
        let mut row_clone = row.clone();
        row_clone.finalize_with_fisher_fallback(
            crate::vectorized_batch_processor::FisherHeadline::default(),
        );
        assert_eq!(
            row_clone.beta, beta_before_second_finalize,
            "calling finalize twice must not re-apply reorientation (idempotency guard)"
        );
    }

    /// Ref-major companion to
    /// `process_qt_variant_keeps_alt_major_row_on_stored_alt`.
    /// QT stays on stored ALT, so `genotype_recoded` is false, the row is
    /// not reoriented, and beta / allele counts equal the stored-ALT fit.
    #[test]
    fn process_qt_variant_leaves_ref_major_row_unreoriented() {
        use std::sync::Arc;

        let n_samples = 10u32;
        let mut config = super::super::super::VectorizedBatchConfig::default();
        config.min_qt_samples = 2;

        let master_sample_ids: Vec<String> = (0..n_samples).map(|i| format!("s{i}")).collect();
        let processor = super::super::super::VectorizedBatchProcessorBuilder::new(
            master_sample_ids,
            config,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor should build");

        // 3 alt-homs (dosage 2), 7 ref-homs (dosage 0). Mean dosage is 0.6.
        // QT stays on stored ALT and does not reorient at emit.
        let mut variant = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        for i in 0..3u32 {
            variant.encoded_homs.add(i);
        }

        // y = 2 * g_alt, then centered (ALT slope +2, no flip involved).
        let raw_y: Vec<f64> = (0..n_samples)
            .map(|i| if i < 3 { 4.0 } else { 0.0 })
            .collect();
        let mean_y = raw_y.iter().sum::<f64>() / n_samples as f64;
        let adjusted_y_local: Vec<f64> = raw_y.iter().map(|y| y - mean_y).collect();

        let design = Array2::<f64>::ones((adjusted_y_local.len(), 1));
        let pack = fitted_pack(&design, adjusted_y_local, 1.0);

        let mut results = Vec::new();
        let mut stats = RowEffectiveMacFilterStats::default();
        let sample_set_id = Arc::from("all_samples");
        process_qt_variant(
            &processor,
            &variant,
            &solo(pack),
            covariate_rows(&design),
            &sample_set_id,
            &mut results,
            &mut stats,
            super::shared::ComplementScope::Master {
                master_n_samples: processor.master_sample_ids().len() as u32,
            },
        )
        .expect("variant scored");

        assert_eq!(results.len(), 1, "expected one QT association row");
        let row = &results[0];

        assert_eq!(
            row.genotype_recoded,
            Some(false),
            "QT stays on stored ALT; genotype_recoded is false"
        );
        assert!(
            !row.reoriented,
            "an unflipped row must not be marked reoriented"
        );

        let beta = f64::from(row.beta.expect("beta"));
        assert!(
            (beta - 2.0).abs() < 1e-8,
            "raw ALT-coded slope is +2 and must pass through unchanged, got {beta}"
        );
        assert_eq!(
            row.table.n_alt_alleles, 6,
            "ALT allele count = 3 alt-hom samples * 2 (no swap)"
        );
        assert_eq!(
            row.table.n_ref_alleles, 14,
            "REF allele count = 7 ref-hom samples * 2 (no swap)"
        );
    }

    /// The skip is relative to `gᵀg`, with the old absolute floor kept.
    #[test]
    fn residual_variance_floor_is_relative_to_genotype_norm() {
        // Roundoff-sized next to a common genotype's gᵀg: the absolute rule
        // alone kept this row.
        assert!(genotype_in_covariate_span(1e-11, 1e3));
        // The same s_gg is a real share of a tiny gᵀg.
        assert!(!genotype_in_covariate_span(1e-11, 1e-2));
        // Below the absolute floor stays skipped whatever gᵀg is.
        assert!(genotype_in_covariate_span(5e-13, 1e-6));
        // Above the absolute floor, only the relative one decides.
        assert!(genotype_in_covariate_span(5e-12, 1e5));
        assert!(!genotype_in_covariate_span(5e-12, 1e-3));
    }
}
