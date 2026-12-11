use croaring::Bitmap;
use ndarray::Array2;

use super::NOT_IN_PROJECTION;

#[inline(always)]
pub(super) fn accumulate_scaled_row_unrolled(xtwg: &mut [f64], row: &[f64], scale: f64) {
    let mut j = 0usize;
    let n_covars = xtwg.len();
    while j + 3 < n_covars {
        xtwg[j] += scale * row[j];
        xtwg[j + 1] += scale * row[j + 1];
        xtwg[j + 2] += scale * row[j + 2];
        xtwg[j + 3] += scale * row[j + 3];
        j += 4;
    }
    while j < n_covars {
        xtwg[j] += scale * row[j];
        j += 1;
    }
}

#[inline(always)]
pub(super) fn dot_unrolled(lhs: &[f64], rhs: &[f64]) -> f64 {
    let mut j = 0usize;
    let n = lhs.len();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    while j + 3 < n {
        s0 += lhs[j] * rhs[j];
        s1 += lhs[j + 1] * rhs[j + 1];
        s2 += lhs[j + 2] * rhs[j + 2];
        s3 += lhs[j + 3] * rhs[j + 3];
        j += 4;
    }
    let mut sum = s0 + s1 + s2 + s3;
    while j < n {
        sum += lhs[j] * rhs[j];
        j += 1;
    }
    sum
}

#[inline(always)]
pub(super) fn mat_vec_mul_into(inv_xtwx: &Array2<f64>, x: &[f64], out: &mut [f64]) {
    for (i, out_slot) in out.iter_mut().enumerate() {
        let row = inv_xtwx.row(i);
        if let Some(row_slice) = row.as_slice() {
            *out_slot = dot_unrolled(row_slice, x);
        } else {
            let mut sum = 0.0;
            for j in 0..x.len() {
                sum += row[j] * x[j];
            }
            *out_slot = sum;
        }
    }
}

/// Score the carrier-side accumulation for a single variant against the
/// score-test bookkeeping. `bitmap` is iterated in master sample indices;
/// `master_to_projection[master]` is the projection position that indexes
/// `weights`, `residuals` and the row-major `covariate_rows`.
#[inline(always)]
pub(super) fn accumulate_bitmap_contribution(
    bitmap: &Bitmap,
    master_to_projection: &[u32],
    weights: &[f64],
    residuals: &[f64],
    covariate_rows: &[f64],
    n_covars: usize,
    genotype_scale: f64,
    xtwg: &mut [f64],
    carrier_score: &mut f64,
    carrier_info: &mut f64,
) -> usize {
    let genotype_scale_sq = genotype_scale * genotype_scale;
    let mut mapped_count = 0usize;
    for master_u32 in bitmap.iter() {
        let master_idx = master_u32 as usize;
        if master_idx >= master_to_projection.len() {
            continue;
        }
        let dense = master_to_projection[master_idx];
        if dense == NOT_IN_PROJECTION {
            continue;
        }
        let dense = dense as usize;
        debug_assert!(
            dense < weights.len()
                && dense < residuals.len()
                && (dense + 1) * n_covars <= covariate_rows.len(),
            "projection position {dense} out of range (weights={}, rows={})",
            weights.len(),
            covariate_rows.len() / n_covars.max(1),
        );

        mapped_count += 1;
        let w = weights[dense];
        let wg = genotype_scale * w;
        let row_start = dense * n_covars;
        let row = &covariate_rows[row_start..row_start + n_covars];
        accumulate_scaled_row_unrolled(xtwg, row, wg);
        *carrier_score += genotype_scale * residuals[dense];
        *carrier_info += genotype_scale_sq * w;
    }
    mapped_count
}

/// XtWg-only carrier accumulation (no residual / info bookkeeping), indexed
/// as [`accumulate_bitmap_contribution`].
#[inline(always)]
pub(super) fn accumulate_bitmap_xtwg(
    bitmap: &Bitmap,
    master_to_projection: &[u32],
    weights: &[f64],
    covariate_rows: &[f64],
    n_covars: usize,
    genotype_scale: f64,
    xtwg: &mut [f64],
) -> usize {
    let mut mapped_count = 0usize;
    if genotype_scale.abs() <= f64::EPSILON {
        return mapped_count;
    }
    for master_u32 in bitmap.iter() {
        let master_idx = master_u32 as usize;
        if master_idx >= master_to_projection.len() {
            continue;
        }
        let dense = master_to_projection[master_idx];
        if dense == NOT_IN_PROJECTION {
            continue;
        }
        let dense = dense as usize;
        debug_assert!(
            dense < weights.len() && (dense + 1) * n_covars <= covariate_rows.len(),
            "projection position {dense} out of range (weights={}, rows={})",
            weights.len(),
            covariate_rows.len() / n_covars.max(1),
        );

        mapped_count += 1;
        let wg = genotype_scale * weights[dense];
        let row_start = dense * n_covars;
        let row = &covariate_rows[row_start..row_start + n_covars];
        accumulate_scaled_row_unrolled(xtwg, row, wg);
    }
    mapped_count
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 3-sample projection over 15 master samples: masters {3, 9, 14} are
    /// projection positions {0, 1, 2}, and master 5 is gated out. The rows
    /// hold only those three positions, so a read by master index runs past
    /// them. Returns (map, weights, residuals, rows).
    fn gated_interior_fixture() -> (Vec<u32>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut map = vec![NOT_IN_PROJECTION; 15];
        map[3] = 0;
        map[9] = 1;
        map[14] = 2;
        let weights = vec![0.5, 0.25, 2.0];
        let residuals = vec![0.1, 0.2, 0.4];
        let rows = vec![1.0, 2.0, 1.0, 3.0, 1.0, 5.0];
        (map, weights, residuals, rows)
    }

    /// A bitmap covering the mapped samples, the gated sample (5), and a master
    /// index past the end of the map (99). Only 3, 9, 14 should contribute.
    fn carrier_bitmap() -> Bitmap {
        let mut b = Bitmap::new();
        for m in [3u32, 5, 9, 14, 99] {
            b.add(m);
        }
        b
    }

    /// Hand-computed expectation for genotype_scale = 2.0 over the fixture:
    /// per carrier i, xtwg += (gs*w_i)*row_i, carrier_score += gs*r_i,
    /// carrier_info += gs^2 * w_i.
    ///   m3 (pos0): wg=1.0  -> [1.0, 2.0]   cs+=0.2  ci+=2.0
    ///   m9 (pos1): wg=0.5  -> [0.5, 1.5]   cs+=0.4  ci+=1.0
    ///   m14(pos2): wg=4.0  -> [4.0, 20.0]  cs+=0.8  ci+=8.0
    const EXPECTED_XTWG: [f64; 2] = [5.5, 23.5];
    const EXPECTED_CARRIER_SCORE: f64 = 1.4;
    const EXPECTED_CARRIER_INFO: f64 = 11.0;

    fn assert_close(a: f64, b: f64, what: &str) {
        assert!((a - b).abs() < 1e-12, "{what}: got {a}, expected {b}");
    }

    #[test]
    fn contribution_reads_each_carriers_row_by_projection_position_and_skips_gaps() {
        let (map, weights, residuals, rows) = gated_interior_fixture();
        let mut xtwg = [0.0; 2];
        let mut carrier_score = 0.0;
        let mut carrier_info = 0.0;
        let mapped = accumulate_bitmap_contribution(
            &carrier_bitmap(),
            &map,
            &weights,
            &residuals,
            &rows,
            2,
            2.0,
            &mut xtwg,
            &mut carrier_score,
            &mut carrier_info,
        );
        assert_eq!(mapped, 3, "gated (5) and out-of-range (99) masters skipped");
        assert_close(xtwg[0], EXPECTED_XTWG[0], "xtwg[0]");
        assert_close(xtwg[1], EXPECTED_XTWG[1], "xtwg[1]");
        assert_close(carrier_score, EXPECTED_CARRIER_SCORE, "carrier_score");
        assert_close(carrier_info, EXPECTED_CARRIER_INFO, "carrier_info");
    }

    #[test]
    fn xtwg_only_matches_the_contribution_xtwg_and_skips_gaps() {
        let (map, weights, _residuals, rows) = gated_interior_fixture();
        let mut xtwg = [0.0; 2];
        let mapped =
            accumulate_bitmap_xtwg(&carrier_bitmap(), &map, &weights, &rows, 2, 2.0, &mut xtwg);
        assert_eq!(mapped, 3);
        for (got, expected) in xtwg.into_iter().zip(EXPECTED_XTWG) {
            assert_close(got, expected, "xtwg");
        }
    }

    #[test]
    fn xtwg_zero_genotype_scale_is_noop() {
        let (map, weights, _residuals, rows) = gated_interior_fixture();
        let mut xtwg = vec![0.0; 2];
        let mapped =
            accumulate_bitmap_xtwg(&carrier_bitmap(), &map, &weights, &rows, 2, 0.0, &mut xtwg);
        assert_eq!(mapped, 0);
        assert_eq!(xtwg, vec![0.0, 0.0]);
    }
}
