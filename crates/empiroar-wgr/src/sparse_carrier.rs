use crate::entities::WgrError;
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{fill_matrix_columns_for_dataset, DatasetGenotypeCoding};
use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayViewMut1, Axis};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeDispatchPath {
    DenseMatrix,
    SparseCarrierFirst,
}

#[derive(Debug, Clone, Copy)]
pub struct SparseCarrierPolicy {
    pub min_samples: usize,
    pub min_variants: usize,
    pub max_non_ref_ratio: f64,
}

const STRICT_SPARSE_CARRIER_POLICY: SparseCarrierPolicy = SparseCarrierPolicy {
    min_samples: 10_000,
    min_variants: 128,
    max_non_ref_ratio: 0.03,
};

pub struct SparseVariantView<'a> {
    pub hets: &'a Bitmap,
    pub encoded_homs: &'a Bitmap,
    pub missings: &'a Bitmap,
}

impl<'a> SparseVariantView<'a> {
    #[inline]
    pub fn non_ref_count(&self) -> usize {
        self.hets.cardinality() as usize + self.encoded_homs.cardinality() as usize
    }
}

pub fn build_sparse_variant_views(variants: &[ETXRoaringGenotype]) -> Vec<SparseVariantView<'_>> {
    variants
        .iter()
        .map(|variant| SparseVariantView {
            hets: &variant.hets,
            encoded_homs: &variant.encoded_homs,
            missings: &variant.missings,
        })
        .collect()
}

pub fn select_decode_dispatch_path(
    views: &[SparseVariantView<'_>],
    n_samples: usize,
) -> DecodeDispatchPath {
    let policy = STRICT_SPARSE_CARRIER_POLICY;
    if n_samples < policy.min_samples || views.len() < policy.min_variants {
        return DecodeDispatchPath::DenseMatrix;
    }

    let total_non_ref: usize = views.iter().map(SparseVariantView::non_ref_count).sum();
    let total_cells = n_samples.saturating_mul(views.len());
    if total_cells == 0 {
        return DecodeDispatchPath::DenseMatrix;
    }
    let non_ref_ratio = total_non_ref as f64 / total_cells as f64;
    if non_ref_ratio <= policy.max_non_ref_ratio {
        DecodeDispatchPath::SparseCarrierFirst
    } else {
        DecodeDispatchPath::DenseMatrix
    }
}

/// Fill a pre-zeroed matrix from sparse bitmap views (no orientation decode).
pub fn densify_sparse_views_direct(
    views: &[SparseVariantView<'_>],
    n_samples: usize,
    matrix: &mut Array2<f64>,
) -> Result<(), WgrError> {
    if matrix.nrows() != n_samples || matrix.ncols() != views.len() {
        return Err(WgrError::InvalidInput(format!(
            "Matrix shape mismatch for sparse densify: got {}x{}, expected {}x{}",
            matrix.nrows(),
            matrix.ncols(),
            n_samples,
            views.len()
        )));
    }

    let should_parallel = n_samples >= 10_000 && views.len() >= 128;
    if should_parallel {
        matrix
            .axis_iter_mut(Axis(1))
            .into_par_iter()
            .zip(views.par_iter())
            .for_each(|(column, view)| {
                fill_column_from_sparse_view(column, view, n_samples);
            });
    } else {
        for (column, view) in matrix.axis_iter_mut(Axis(1)).zip(views.iter()) {
            fill_column_from_sparse_view(column, view, n_samples);
        }
    }

    Ok(())
}

pub fn densify_variants_into_matrix(
    variants: &[ETXRoaringGenotype],
    n_samples: usize,
    matrix: &mut Array2<f64>,
    coding: DatasetGenotypeCoding,
    master_n_samples: u32,
) -> Result<(), WgrError> {
    if matrix.nrows() != n_samples || matrix.ncols() != variants.len() {
        return Err(WgrError::InvalidInput(format!(
            "Matrix shape mismatch for sparse densify: got {}x{}, expected {}x{}",
            matrix.nrows(),
            matrix.ncols(),
            n_samples,
            variants.len()
        )));
    }

    fill_matrix_columns_for_dataset(matrix, variants, coding, master_n_samples)
        .map_err(WgrError::GenotypeCodingMismatch)
}

#[inline]
fn fill_column_from_sparse_view(
    mut column: ArrayViewMut1<'_, f64>,
    view: &SparseVariantView<'_>,
    n_samples: usize,
) {
    let mean = compute_imputed_mean(view, n_samples);
    accumulate_bitmap_scalar(view.hets, 1.0, &mut column, n_samples);
    accumulate_bitmap_scalar(view.encoded_homs, 2.0, &mut column, n_samples);
    accumulate_bitmap_scalar(view.missings, mean, &mut column, n_samples);
}

#[inline]
fn compute_imputed_mean(view: &SparseVariantView<'_>, n_samples: usize) -> f64 {
    let n_alt_hom = view.encoded_homs.cardinality() as f64;
    let n_het = view.hets.cardinality() as f64;
    let n_missing = view.missings.cardinality() as usize;
    let n_non_missing = n_samples.saturating_sub(n_missing);
    if n_non_missing > 0 {
        (2.0 * n_alt_hom + n_het) / n_non_missing as f64
    } else {
        0.0
    }
}

#[inline]
fn accumulate_bitmap_scalar(
    bitmap: &Bitmap,
    scalar: f64,
    column: &mut ArrayViewMut1<'_, f64>,
    n_samples: usize,
) {
    for sample_idx_u32 in bitmap.iter() {
        let sample_idx = sample_idx_u32 as usize;
        if sample_idx < n_samples {
            column[sample_idx] = scalar;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_variant(id: &str, hets: &[u32], homs: &[u32], missings: &[u32]) -> ETXRoaringGenotype {
        let mut v = ETXRoaringGenotype::new(id.to_string());
        v.hets.add_many(hets);
        v.encoded_homs.add_many(homs);
        v.missings.add_many(missings);
        v
    }

    #[test]
    fn dispatch_path_applies_strict_policy_thresholds() {
        let variants = vec![
            make_variant("v1", &[10], &[12], &[]),
            make_variant("v2", &[11], &[], &[99]),
            make_variant("v3", &[12], &[], &[]),
        ];
        let views = build_sparse_variant_views(&variants);
        let path = select_decode_dispatch_path(&views, 1000);
        assert_eq!(path, DecodeDispatchPath::DenseMatrix);
    }

    #[test]
    fn non_ref_count_is_hets_plus_alt_homs() {
        let variant = make_variant("v", &[1, 3, 5], &[7, 9], &[2, 4]);
        let views = build_sparse_variant_views(std::slice::from_ref(&variant));
        // 3 hets + 2 alt-homs; missings do not count toward non-ref.
        assert_eq!(views[0].non_ref_count(), 5);
    }

    #[test]
    fn compute_imputed_mean_uses_non_missing_dosage_mean() {
        // n_samples = 10, missing = {8,9} -> 8 non-missing.
        // dosage sum = 2*alt_homs(1) + hets(2) = 4 -> mean = 4/8 = 0.5.
        let variant = make_variant("v", &[1, 2], &[3], &[8, 9]);
        let views = build_sparse_variant_views(std::slice::from_ref(&variant));
        let mean = compute_imputed_mean(&views[0], 10);
        assert!((mean - 0.5).abs() < 1e-12, "expected 0.5, got {mean}");
    }

    #[test]
    fn compute_imputed_mean_all_missing_is_zero() {
        // Every sample missing -> n_non_missing = 0 -> defined as 0.0.
        let variant = make_variant("v", &[], &[], &[0, 1, 2, 3]);
        let views = build_sparse_variant_views(std::slice::from_ref(&variant));
        let mean = compute_imputed_mean(&views[0], 4);
        assert_eq!(mean, 0.0);
    }

    #[test]
    fn accumulate_bitmap_scalar_ignores_out_of_range_indices() {
        // n_samples = 3, but bitmap carries an index (5) beyond the column.
        let mut bitmap = Bitmap::new();
        bitmap.add_many(&[0, 2, 5]);
        let mut col = Array2::<f64>::zeros((3, 1));
        {
            let mut view = col.column_mut(0);
            accumulate_bitmap_scalar(&bitmap, 2.0, &mut view, 3);
        }
        // Index 5 is silently skipped; 0 and 2 set, 1 untouched.
        assert_eq!(col[[0, 0]], 2.0);
        assert_eq!(col[[1, 0]], 0.0);
        assert_eq!(col[[2, 0]], 2.0);
    }

    #[test]
    fn densify_sparse_views_direct_matches_hand_computed_columns() {
        // 6 samples, 2 variants.
        // v0: hets {1,4}, alt_hom {2}, missing {5}
        //     non-missing = 5, dosage sum = 2*1 + 2 = 4, mean = 0.8
        //     column = [0, 1, 2, 0, 1, 0.8]
        // v1: hets {0}, no alt_hom, missing {3}
        //     non-missing = 5, dosage sum = 1, mean = 0.2
        //     column = [1, 0, 0, 0.2, 0, 0]
        let variants = vec![
            make_variant("v0", &[1, 4], &[2], &[5]),
            make_variant("v1", &[0], &[], &[3]),
        ];
        let views = build_sparse_variant_views(&variants);
        let mut matrix = Array2::<f64>::zeros((6, 2));
        densify_sparse_views_direct(&views, 6, &mut matrix).expect("densify succeeds");

        let expected_v0 = [0.0, 1.0, 2.0, 0.0, 1.0, 0.8];
        let expected_v1 = [1.0, 0.0, 0.0, 0.2, 0.0, 0.0];
        for i in 0..6 {
            assert!(
                (matrix[[i, 0]] - expected_v0[i]).abs() < 1e-12,
                "v0 row {i}: expected {}, got {}",
                expected_v0[i],
                matrix[[i, 0]]
            );
            assert!(
                (matrix[[i, 1]] - expected_v1[i]).abs() < 1e-12,
                "v1 row {i}: expected {}, got {}",
                expected_v1[i],
                matrix[[i, 1]]
            );
        }
    }

    #[test]
    fn densify_column_sum_conserves_allele_dosage() {
        // Invariant: column sum == 2*n_alt_hom + n_het + mean*n_missing, where
        // the missing block contributes mean per missing sample.
        let variant = make_variant("v", &[0, 3, 7], &[1, 5], &[9]);
        let views = build_sparse_variant_views(std::slice::from_ref(&variant));
        let n_samples = 10;
        let mut matrix = Array2::<f64>::zeros((n_samples, 1));
        densify_sparse_views_direct(&views, n_samples, &mut matrix).expect("densify");

        let mean = compute_imputed_mean(&views[0], n_samples);
        let expected_sum = 2.0 * 2.0 + 3.0 + mean * 1.0; // 2 alt-homs, 3 hets, 1 missing
        let actual_sum: f64 = matrix.column(0).sum();
        assert!(
            (actual_sum - expected_sum).abs() < 1e-12,
            "column sum {actual_sum} != conserved dosage {expected_sum}"
        );
    }

    #[test]
    fn densify_into_nonzero_matrix_keeps_hom_ref_unless_cleared() {
        // Sparse fill writes het, alt-hom, and missing. A hom-ref row is
        // never stored, so it stays at whatever the matrix already holds.
        // The low-mem Independent restore depends on that: it zeros the
        // block before densify, or the next trait sees the previous
        // residual in every homozygous-reference row.
        let variants = vec![make_variant("v0", &[1], &[2], &[4])];
        let n_samples = 6;
        let sentinel = -7.5;

        let mut dirty = Array2::from_elem((n_samples, 1), sentinel);
        densify_variants_into_matrix(
            &variants,
            n_samples,
            &mut dirty,
            DatasetGenotypeCoding::STANDARD,
            n_samples as u32,
        )
        .expect("densify into dirty matrix");
        assert_eq!(
            dirty[[0, 0]],
            sentinel,
            "hom-ref row must keep the previous value when the matrix is not zeroed"
        );
        assert_eq!(dirty[[3, 0]], sentinel);
        assert_eq!(dirty[[5, 0]], sentinel);
        assert_eq!(dirty[[1, 0]], 1.0);
        assert_eq!(dirty[[2, 0]], 2.0);
        assert!(dirty[[4, 0]].is_finite());
        assert_ne!(dirty[[4, 0]], sentinel);

        let mut cleared = Array2::from_elem((n_samples, 1), sentinel);
        cleared.fill(0.0);
        densify_variants_into_matrix(
            &variants,
            n_samples,
            &mut cleared,
            DatasetGenotypeCoding::STANDARD,
            n_samples as u32,
        )
        .expect("densify after fill(0)");
        assert_eq!(cleared[[0, 0]], 0.0);
        assert_eq!(cleared[[3, 0]], 0.0);
        assert_eq!(cleared[[5, 0]], 0.0);
        assert_eq!(cleared[[1, 0]], 1.0);
        assert_eq!(cleared[[2, 0]], 2.0);
        assert!((cleared[[4, 0]] - dirty[[4, 0]]).abs() < 1e-12);
    }

    #[test]
    fn densify_sparse_views_direct_rejects_shape_mismatch() {
        let variants = vec![make_variant("v0", &[1], &[], &[])];
        let views = build_sparse_variant_views(&variants);
        // Matrix has wrong row count (5 != 6) for the requested n_samples.
        let mut matrix = Array2::<f64>::zeros((5, 1));
        let err = densify_sparse_views_direct(&views, 6, &mut matrix)
            .expect_err("shape mismatch must be rejected");
        match err {
            WgrError::InvalidInput(msg) => {
                assert!(
                    msg.contains("Matrix shape mismatch"),
                    "unexpected message: {msg}"
                );
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }
}
