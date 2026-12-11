use std::sync::Arc;

use ndarray::{Array1, Array2};

use super::*;

/// Covariate-adjusted phenotype residuals for QT association.
///
/// `values` are standardized to unit variance for the association kernel;
/// `scale` is the sample standard deviation (ddof = 1) of the raw
/// covariate-adjusted residuals in original phenotype units. Reported betas
/// multiply the unit-variance slope by `scale` to match REGENIE's phenotype
/// units per allele copy.
///
/// `transform` spans the covariate design on the fitted samples; its rank
/// includes the intercept. Residual degrees of freedom are `n − rank − 1`,
/// because the tested genotype is one more parameter. The kernel uses it to
/// project the genotype (Frisch–Waugh–Lovell).
#[derive(Debug)]
pub(in super::super) struct QuantitativeResidualFit {
    pub values: Array1<f64>,
    pub scale: f64,
    pub transform: QtCovariateTransform,
}

/// Fit the covariate design on an ancestry's valid samples and return the
/// standardized OLS residuals in local valid-sample order.
///
/// Index-space contract: the returned array has length
/// `valid_ancestry_samples.len()`, and element `i` is the residual for master
/// sample `valid_ancestry_samples[i]`. `ancestry_phenotype_values[i]` must be
/// the phenotype value for that same master sample. Master-space expansion is
/// the caller's responsibility. `covariate_matrix` is indexed by master sample
/// (`covariate_matrix[[master_idx, j]]`).
///
/// When the preflight flag is on, columns [`low_contrast_columns`] names are
/// removed before the basis. The screen is this phenotype's fit cohort, not
/// the ancestry and not a chromosome. Flag off passes the full design.
///
/// [`low_contrast_columns`]: empiroar_regression::covariate_preflight::low_contrast_columns
pub(in super::super) fn compute_ancestry_specific_residuals(
    processor: &VectorizedBatchProcessor,
    covariate_matrix: &Array2<f64>,
    ancestry_phenotype_values: &[f64],
    valid_ancestry_samples: &[usize],
    phenotype_id: &str,
    sample_set_id: &str,
) -> Result<QuantitativeResidualFit, String> {
    debug!(
        "Computing ancestry-specific residuals for phenotype '{}' ancestry '{}': {} samples",
        phenotype_id,
        sample_set_id,
        ancestry_phenotype_values.len()
    );

    if valid_ancestry_samples.is_empty() {
        return Err(format!(
            "No samples with complete covariate data for phenotype '{}' ancestry '{}'",
            phenotype_id, sample_set_id
        ));
    }
    debug_assert_eq!(
        valid_ancestry_samples.len(),
        ancestry_phenotype_values.len(),
        "phenotype values must align one-to-one with valid ancestry samples"
    );

    let n_covs = covariate_matrix.ncols();
    let all_columns: Vec<usize> = (0..n_covs).collect();
    let design = gather(covariate_matrix, valid_ancestry_samples, &all_columns);
    let (design, columns) =
        screen_quantitative_design(processor, design, phenotype_id, sample_set_id);
    let fit = CovariateFit::of(design)?;
    let transform = fit.transform(columns, n_covs);
    let ancestry_phenotype = Array1::from_vec(ancestry_phenotype_values.to_vec());
    let residuals = &ancestry_phenotype - &fit.fitted(&ancestry_phenotype)?;
    let residual_mean = residuals.mean().unwrap_or(0.0);
    let residual_std = residuals.std(1.0);
    let (local_residuals, residual_scale) = if residual_std > 1e-8 {
        (
            residuals.mapv(|x| (x - residual_mean) / residual_std),
            residual_std,
        )
    } else {
        (residuals, 1.0)
    };

    Ok(QuantitativeResidualFit {
        values: local_residuals,
        scale: residual_scale,
        transform,
    })
}

/// Drop low-contrast columns of this phenotype's fit cohort when the flag is
/// on, and record a non-empty drop. Returns the kept design and its column
/// indices. Flag off keeps every column and records nothing. The basis stays
/// a rank truncator and is not told which columns were removed.
fn screen_quantitative_design(
    processor: &VectorizedBatchProcessor,
    design: Array2<f64>,
    phenotype_id: &str,
    sample_set_id: &str,
) -> (Array2<f64>, Vec<usize>) {
    let all_columns: Vec<usize> = (0..design.ncols()).collect();
    if !processor.covariate_preflight_enabled() {
        return (design, all_columns);
    }
    let dropped = empiroar_regression::covariate_preflight::low_contrast_columns(&design);
    if dropped.is_empty() {
        return (design, all_columns);
    }
    processor.record_preflight_remediation(
        sample_set_id,
        phenotype_id,
        empiroar_regression::covariate_preflight::PreflightFailureKind::LowContrast,
        empiroar_regression::covariate_preflight::RemediationOutcome::Remediated,
        dropped.clone(),
    );
    let kept: Vec<usize> = all_columns
        .into_iter()
        .filter(|column| dropped.binary_search(column).is_err())
        .collect();
    (design.select(ndarray::Axis(1), &kept), kept)
}

/// A singular value is retained when it clears
/// `eps * σ_max * max(n, k)`. An absolute cutoff is scale-dependent: `1e-8`
/// drops a column whose entries are `1e-6` and keeps a null direction whose
/// entries are `1e3`.
fn singular_value_is_retained(sigma: f64, sigma_max: f64, n_rows: usize, n_cols: usize) -> bool {
    let scale = sigma_max * (n_rows.max(n_cols) as f64);
    sigma > f64::EPSILON * scale
}

/// `X[rows, columns]`, row-major, copied a row at a time.
fn gather(covariates: &Array2<f64>, rows: &[usize], columns: &[usize]) -> Array2<f64> {
    let every_column =
        columns.len() == covariates.ncols() && columns.iter().copied().eq(0..columns.len());
    let mut design = Array2::zeros((rows.len(), columns.len()));
    for (mut target, &row) in design.rows_mut().into_iter().zip(rows) {
        let source = covariates.row(row);
        if every_column {
            target.assign(&source);
        } else {
            for (value, &column) in target.iter_mut().zip(columns) {
                *value = source[column];
            }
        }
    }
    design
}

/// Divide every column of a row-major `design` by its norm, in two
/// row-major passes. A zero or non-finite norm counts as 1, so that column
/// stays as it is (zero, for an emptied covariate).
fn scale_columns(design: &mut Array2<f64>) -> Vec<f64> {
    let mut sum_sq = vec![0.0; design.ncols()];
    for row in design.rows() {
        for (acc, &value) in sum_sq.iter_mut().zip(row) {
            *acc += value * value;
        }
    }
    let norms: Vec<f64> = sum_sq
        .into_iter()
        .map(|sum| {
            let norm = sum.sqrt();
            if norm > 0.0 && norm.is_finite() {
                norm
            } else {
                1.0
            }
        })
        .collect();
    for mut row in design.rows_mut() {
        for (value, &norm) in row.iter_mut().zip(&norms) {
            *value /= norm;
        }
    }
    norms
}

/// The thin factorization of one covariate design `D`: `D S⁻¹ = Q R` by
/// Householder QR in the design's own buffer, with `S` the column norms,
/// then `R = U Σ Vᵀ`. The residual fit, the LOCO refit and the tests all
/// factor through it.
///
/// Unit-norm columns make the rank cutoff and the error of the transform
/// independent of covariate units (age next to age²). `ndarray-linalg`'s
/// `qr` copies the design and copies `Q` out again, and its SVD of an
/// `n × k` matrix requests `JobSvd::All` (an `n × n` `U`); factoring in place
/// and taking the SVD of the `k × k` `R` keeps one `n × k` array per fit,
/// and a refit never forms `Q`.
///
/// The singular values of `R` are those of the scaled design, and `Q · U_R`
/// is an orthonormal basis of its column space. Rank is the number of
/// singular values above the relative cutoff, so a duplicate column —
/// wherever it sits — does not consume a retained direction. Selecting raw
/// columns of the unpivoted `Q` cannot do this: a dependent middle column
/// makes `R[j, j]` tiny while a later `Q[:, j]` is not a basis vector of
/// the column space.
struct CovariateFit {
    /// The scaled design's Householder reflectors; `orgqr` turns them into
    /// `Q`, whose first `min(n, k)` columns are the thin `Q`.
    reflectors: Array2<f64>,
    tau: Vec<f64>,
    /// `min(n, k) × rank`.
    u_retained: Array2<f64>,
    /// `k × rank`, `S⁻¹ V_r Σ_r⁻¹`, so `D · transform = Q · U_r`.
    transform: Array2<f64>,
    /// Rows and columns of the factor whose SVD decided the rank. Present
    /// in tests so a regression back to SVD of the `n × k` design fails
    /// without a wall-clock bound.
    #[cfg(test)]
    rank_factor_shape: (usize, usize),
}

impl CovariateFit {
    fn of(mut design: Array2<f64>) -> Result<Self, String> {
        use ndarray_linalg::{AllocatedArray, AllocatedArrayMut, Lapack, SVD};
        if design.nrows() == 0 || design.ncols() == 0 {
            return Err("quantitative covariate design is empty".to_string());
        }
        let column_norms = scale_columns(&mut design);
        let layout = design
            .layout()
            .map_err(|e| format!("quantitative covariate design layout: {}", e))?;
        let buffer = design
            .as_allocated_mut()
            .map_err(|e| format!("quantitative covariate design is not contiguous: {}", e))?;
        let tau = f64::householder(layout, buffer)
            .map_err(|e| format!("QR failed for quantitative covariate basis: {}", e))?;
        let diagonal = design.nrows().min(design.ncols());
        let r = Array2::from_shape_fn((diagonal, design.ncols()), |(row, column)| {
            if column >= row {
                design[[row, column]]
            } else {
                0.0
            }
        });
        // `r` is `min(n, k) × k`. SVD of the `n × k` design would request an
        // `n × n` `U` (ndarray-linalg 0.18, `JobSvd::All`).
        #[cfg(test)]
        let rank_factor_shape = (r.nrows(), r.ncols());
        let (u_r, sigma, vt) = r
            .svd(true, true)
            .map_err(|e| format!("SVD failed for quantitative covariate R factor: {}", e))?;
        let u_r = u_r.ok_or_else(|| "SVD of R returned no left singular vectors".to_string())?;
        let vt = vt.ok_or_else(|| "SVD of R returned no right singular vectors".to_string())?;
        let sigma_max = sigma.iter().copied().fold(0.0_f64, f64::max);
        let n_factors = sigma.len().min(u_r.ncols());
        let retained: Vec<usize> = (0..n_factors)
            .filter(|&j| {
                singular_value_is_retained(sigma[j], sigma_max, design.nrows(), design.ncols())
            })
            .collect();
        if retained.is_empty() {
            return Err(
                "quantitative covariate design has no direction above the rank cutoff".to_string(),
            );
        }
        let mut u_retained = Array2::zeros((u_r.nrows(), retained.len()));
        let mut transform = Array2::zeros((vt.ncols(), retained.len()));
        for (dest, &src) in retained.iter().enumerate() {
            u_retained.column_mut(dest).assign(&u_r.column(src));
            let inv_sigma = 1.0 / sigma[src];
            for (row, &v) in vt.row(src).iter().enumerate() {
                transform[[row, dest]] = v * inv_sigma / column_norms[row];
            }
        }
        Ok(Self {
            reflectors: design,
            tau,
            u_retained,
            transform,
            #[cfg(test)]
            rank_factor_shape,
        })
    }

    /// The transform over all `n_cols` covariate columns, zero on the
    /// columns this design left out; `columns` names this design's columns.
    fn transform(&self, columns: Vec<usize>, n_cols: usize) -> QtCovariateTransform {
        let rank = self.transform.ncols();
        let mut transpose = vec![0.0; rank * n_cols].into_boxed_slice();
        for (kept, &column) in columns.iter().enumerate() {
            for r in 0..rank {
                transpose[r * n_cols + column] = self.transform[[kept, r]];
            }
        }
        QtCovariateTransform {
            transpose,
            n_cols,
            columns: columns.into_boxed_slice(),
        }
    }

    /// `Q U_r U_rᵀ Qᵀ y`, the fitted values, without forming the `n × rank`
    /// basis.
    fn fitted(self, y: &Array1<f64>) -> Result<Array1<f64>, String> {
        let (q, u_retained) = self.into_q()?;
        let coefficients = u_retained.dot(&u_retained.t().dot(&q.t().dot(y)));
        Ok(q.dot(&coefficients))
    }

    /// The thin `Q` (`n × min(n, k)`) and `U_r`.
    fn into_q(mut self) -> Result<(Array2<f64>, Array2<f64>), String> {
        use ndarray_linalg::{AllocatedArray, AllocatedArrayMut, Lapack};
        let layout = self
            .reflectors
            .layout()
            .map_err(|e| format!("quantitative covariate design layout: {}", e))?;
        let buffer = self
            .reflectors
            .as_allocated_mut()
            .map_err(|e| format!("quantitative covariate design is not contiguous: {}", e))?;
        f64::q(layout, buffer, &self.tau)
            .map_err(|e| format!("forming Q failed for quantitative covariate basis: {}", e))?;
        let diagonal = self.reflectors.nrows().min(self.reflectors.ncols());
        let q = self.reflectors.slice_move(ndarray::s![.., ..diagonal]);
        Ok((q, self.u_retained))
    }
}

/// Orthonormal basis of the covariate column space, and the shape of the
/// factor whose SVD decided the rank.
#[cfg(test)]
pub(in super::super) fn orthonormal_covariate_basis(
    design: &Array2<f64>,
) -> Result<(Array2<f64>, (usize, usize)), String> {
    let fit = CovariateFit::of(design.clone())?;
    let shape = fit.rank_factor_shape;
    let (q, u_retained) = fit.into_q()?;
    Ok((q.dot(&u_retained), shape))
}

/// The covariate basis of one cohort without its rows.
///
/// With `X` the master covariate matrix and `T` this `n_cols × rank`
/// transform, `Q = X[rows] · T` is an orthonormal basis of `X[rows, kept]`
/// for the rows it was fit on, so `Qᵀv = Tᵀ(X[rows]ᵀ v)` and `Q` is never
/// stored. Rows of `T` for columns the screen dropped are zero.
#[derive(Debug)]
pub(in super::super) struct QtCovariateTransform {
    /// `Tᵀ`, row-major `rank × n_cols`, `rank ≥ 1`.
    transpose: Box<[f64]>,
    n_cols: usize,
    /// Columns the screen kept, ascending. A refit reads only these.
    columns: Box<[usize]>,
}

impl QtCovariateTransform {
    /// Fit on `rows` of `covariates`, keeping `columns`.
    fn fit(covariates: &Array2<f64>, rows: &[usize], columns: &[usize]) -> Result<Self, String> {
        let fit = CovariateFit::of(gather(covariates, rows, columns))?;
        Ok(fit.transform(columns.to_vec(), covariates.ncols()))
    }

    #[cfg(test)]
    pub(in super::super) fn fit_for_test(
        covariates: &Array2<f64>,
        rows: &[usize],
        columns: &[usize],
    ) -> Result<Self, String> {
        Self::fit(covariates, rows, columns)
    }

    /// This transform's columns refit on `rows`, the fit rows a LOCO drop
    /// left in a cohort.
    fn refit(&self, covariates: &Array2<f64>, rows: &[usize]) -> Result<Self, String> {
        Self::fit(covariates, rows, &self.columns)
    }

    pub(in super::super) fn rank(&self) -> usize {
        self.transpose.len() / self.n_cols
    }

    fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// `Tᵀx`, for `x = X[rows]ᵀ v` of length `n_cols`.
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.transpose
            .chunks_exact(self.n_cols)
            .map(|row| row.iter().zip(x).map(|(t, v)| t * v).sum())
            .collect()
    }

    #[cfg(test)]
    pub(in super::super) fn apply_for_test(&self, x: &[f64]) -> Vec<f64> {
        self.apply(x)
    }

    /// `(‖Tᵀx‖², (Tᵀx)·q)` without allocating.
    #[inline]
    pub(in super::super) fn norm_sq_and_dot(&self, x: &[f64], q: &[f64]) -> (f64, f64) {
        let mut norm_sq = 0.0;
        let mut dot = 0.0;
        for (row, &q_value) in self.transpose.chunks_exact(self.n_cols).zip(q) {
            let projected: f64 = row.iter().zip(x).map(|(t, v)| t * v).sum();
            norm_sq += projected * projected;
            dot += projected * q_value;
        }
        (norm_sq, dot)
    }

    /// Row `column` of `T`: that covariate's weight in each basis direction.
    #[cfg(test)]
    pub(in super::super) fn row_of_t(&self, column: usize) -> Vec<f64> {
        self.transpose
            .chunks_exact(self.n_cols)
            .map(|row| row[column])
            .collect()
    }

    /// `X[rows] · T`, the basis this transform stands for.
    #[cfg(test)]
    pub(in super::super) fn basis_on(
        &self,
        covariates: &Array2<f64>,
        rows: &[usize],
    ) -> Array2<f64> {
        let t = Array2::from_shape_vec((self.rank(), self.n_cols), self.transpose.to_vec())
            .expect("rank x n_cols");
        covariates.select(ndarray::Axis(0), rows).dot(&t.t())
    }
}

/// Master-indexed adjusted response and covariate transform for one
/// quantitative pack.
///
/// Finite `adjusted_y_by_master` entries are the analysed cohort. Every other
/// master index is NaN. `q_y` is `Qᵀ y'` after LOCO subtraction. `sum_yy` is
/// `‖y'‖² − ‖q_y‖²`, the residual sum of squares of the response on this
/// cohort's basis.
pub(in super::super) struct QtMasterResponse {
    pub(in super::super) adjusted_y_by_master: Vec<f64>,
    pub(in super::super) sum_yy: f64,
    pub(in super::super) q_y: Vec<f64>,
    pub(in super::super) transform: Arc<QtCovariateTransform>,
}

impl QtMasterResponse {
    /// `covariates` is the master covariate matrix the residual was fit on.
    pub(in super::super) fn from_cohort(
        cohort: &PhenotypeEligibleCohort,
        residual: &QtAncestryResidual,
        loco_offsets: Option<&[f64]>,
        covariates: &Array2<f64>,
    ) -> Result<Self, String> {
        let n_master = covariates.nrows();
        if residual.residuals.len() != n_master {
            return Err(format!(
                "quantitative residuals have length {} and the covariate matrix has {} rows",
                residual.residuals.len(),
                n_master
            ));
        }
        if let Some(offsets) = loco_offsets {
            if offsets.len() != n_master {
                return Err(format!(
                    "dense LOCO offsets have length {} and the master sample list has length {}",
                    offsets.len(),
                    n_master
                ));
            }
        }
        let slice_transform = &residual.covariate_transform;
        if slice_transform.n_cols() != covariates.ncols() {
            return Err(format!(
                "quantitative covariate transform has {} columns and the covariate matrix has {}",
                slice_transform.n_cols(),
                covariates.ncols()
            ));
        }
        let mut adjusted_y_by_master = vec![f64::NAN; n_master];
        let mut sum_y2 = 0.0;
        for master_idx in cohort.mask().iter() {
            let master_idx = master_idx as usize;
            let mut y = residual.residuals[master_idx];
            if let Some(offsets) = loco_offsets {
                y -= offsets[master_idx];
            }
            adjusted_y_by_master[master_idx] = y;
            sum_y2 += y * y;
        }

        // The residual fit's basis is orthonormal on the fit rows, not on a
        // later subset. A LOCO drop removes rows, so `X[cohort] · T` is no
        // longer orthonormal and the cohort needs its own transform.
        let cohort_rows: Vec<usize> = residual
            .fit_rows
            .iter()
            .copied()
            .filter(|&master_idx| adjusted_y_by_master[master_idx].is_finite())
            .collect();
        if cohort_rows.is_empty() {
            return Err("quantitative cohort has no residual-fit rows".to_string());
        }
        let transform = if cohort_rows.len() == residual.fit_rows.len() {
            Arc::clone(slice_transform)
        } else {
            Arc::new(slice_transform.refit(covariates, &cohort_rows)?)
        };
        let mut x_y = vec![0.0; covariates.ncols()];
        for &master_idx in &cohort_rows {
            let y = adjusted_y_by_master[master_idx];
            for (slot, x) in x_y.iter_mut().zip(covariates.row(master_idx)) {
                *slot += x * y;
            }
        }
        let q_y = transform.apply(&x_y);
        let q_y_norm_sq: f64 = q_y.iter().map(|value| value * value).sum();
        Ok(Self {
            adjusted_y_by_master,
            sum_yy: sum_y2 - q_y_norm_sq,
            q_y,
            transform,
        })
    }
}

#[cfg(test)]
pub(in super::super) mod tests {
    use std::sync::Arc;

    use super::*;

    /// Flag-off processor. The level drop is gated on the flag; these callers
    /// exercise the SVD rank truncator, which does not record column names.
    pub(in super::super) fn qt_test_processor(preflight_on: bool) -> VectorizedBatchProcessor {
        let config = VectorizedBatchConfig {
            covariate_preflight_auto_remediate: preflight_on,
            min_qt_samples: 2,
            ..VectorizedBatchConfig::default()
        };
        VectorizedBatchProcessorBuilder::new(
            vec!["s0".to_string()],
            config,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        )
        .with_covariate_column_names(vec![
            "intercept".to_string(),
            "cov1".to_string(),
            "cov2".to_string(),
            "cov3".to_string(),
        ])
        .build()
        .expect("qt test processor")
    }

    #[test]
    fn qt_residualization_tolerates_rank_deficient_design() {
        // The preflight flag gates the level drop, not this SVD. A duplicated
        // column has no singleton level, so the flag-off and flag-on paths
        // both leave it to the rank truncator, which drops the null direction
        // without recording a column name.
        let n = 20usize;
        let mut covariates = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            covariates[[i, 0]] = 1.0;
            covariates[[i, 1]] = i as f64;
            covariates[[i, 2]] = i as f64; // exact duplicate ⇒ rank-deficient
        }
        let phenotype: Vec<f64> = (0..n).map(|i| 0.5 * i as f64 + (i % 3) as f64).collect();
        let valid: Vec<usize> = (0..n).collect();

        let fit = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &covariates,
            &phenotype,
            &valid,
            "qt",
            "pop1",
        )
        .expect("rank-deficient QT design must still produce residuals via the pseudo-inverse");
        assert_eq!(fit.values.len(), n);
        assert!(fit.values.iter().all(|v| v.is_finite()));

        // The duplicate is the last column, so slicing the first `rank`
        // columns would also pass. Put the duplicate in the middle: an
        // unpivoted QR then has a near-zero `R[2, 2]` and a full `R[3, 3]`.
        // Keeping the first three Q columns retains the null direction and
        // drops the independent covariate, so residuals would differ from
        // the deduplicated design.
        let mut middle = Array2::<f64>::zeros((n, 4));
        for i in 0..n {
            let z = ((i * 3) % 7) as f64;
            middle[[i, 0]] = 1.0;
            middle[[i, 1]] = i as f64;
            middle[[i, 2]] = i as f64;
            middle[[i, 3]] = z;
        }
        let mut reduced = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            reduced[[i, 0]] = middle[[i, 0]];
            reduced[[i, 1]] = middle[[i, 1]];
            reduced[[i, 2]] = middle[[i, 3]];
        }
        let with_duplicate = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &middle,
            &phenotype,
            &valid,
            "qt",
            "pop1",
        )
        .expect("middle duplicate must still residualize");
        let without_duplicate = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &reduced,
            &phenotype,
            &valid,
            "qt",
            "pop1",
        )
        .expect("deduplicated design must residualize");
        assert_eq!(
            with_duplicate.transform.rank(),
            3,
            "middle duplicate must not consume a retained column"
        );
        for (left, right) in with_duplicate.values.iter().zip(&without_duplicate.values) {
            assert!(
                (left - right).abs() < 1e-8,
                "middle-duplicate residuals {left} differ from deduplicated {right}"
            );
        }

        // A scalar multiple of an existing column is numerically null and
        // must not consume a retained direction. An independent direction
        // at 1e-8 times the covariate is above the relative cutoff and must
        // be kept. A relative perturbation of an existing column is still
        // null, so that construction cannot cross the cutoff.
        let mut tiny = Array2::<f64>::zeros((n, 3));
        let mut kept = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            let z = ((i * 3) % 7) as f64;
            tiny[[i, 0]] = 1.0;
            tiny[[i, 1]] = i as f64;
            tiny[[i, 2]] = 1e-6 * (i as f64);
            kept[[i, 0]] = 1.0;
            kept[[i, 1]] = i as f64;
            kept[[i, 2]] = (i as f64) + 1e-8 * z;
        }
        let tiny_fit = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &tiny,
            &phenotype,
            &valid,
            "qt",
            "pop1",
        )
        .expect("scalar multiple must residualize");
        assert_eq!(
            tiny_fit.transform.rank(),
            2,
            "a scalar multiple must fall below the relative rank cutoff"
        );
        let kept_fit = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &kept,
            &phenotype,
            &valid,
            "qt",
            "pop1",
        )
        .expect("independent perturbation must residualize");
        assert_eq!(
            kept_fit.transform.rank(),
            3,
            "a 1e-8 independent direction must stay above the rank cutoff"
        );
    }
    /// Rank detection must not SVD the `n × k` design. `ndarray-linalg` 0.18
    /// materialises an `n × n` `U` for that call, which is about 2 TB at
    /// biobank scale (~500k samples). The thin route is QR of `n × k` plus SVD of the
    /// `k × k` `R`. The returned factor shape is what fails if the SVD moves
    /// back onto the design; a wall-clock bound does not, because coverage
    /// instrumentation makes the thin route itself slower than one second
    /// at `n = 200_000`.
    #[test]
    fn covariate_basis_scales_with_columns_not_cohort_squared() {
        let n = 200_000usize;
        let k = 8usize;
        let mut design = Array2::<f64>::zeros((n, k));
        for i in 0..n {
            design[[i, 0]] = 1.0;
            for j in 1..k {
                design[[i, j]] = ((i * (j + 1)) % 97) as f64 / 97.0;
            }
        }
        // A duplicate in the middle must not consume a retained column.
        for i in 0..n {
            design[[i, 3]] = design[[i, 1]];
        }
        let (basis, factor) = orthonormal_covariate_basis(&design).expect("thin covariate basis");
        assert_eq!(basis.nrows(), n);
        assert_eq!(basis.ncols(), k - 1, "middle duplicate drops one column");
        assert_eq!(
            factor,
            (k, k),
            "rank SVD is of the k×k R; an n×k design SVD is the regression"
        );
        // The retained columns are orthonormal: QᵀQ = I.
        let gram = basis.t().dot(&basis);
        for col in 0..basis.ncols() {
            for row in 0..basis.ncols() {
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!(
                    (gram[[row, col]] - expected).abs() < 1e-8,
                    "QᵀQ[{row}, {col}] = {}",
                    gram[[row, col]]
                );
            }
        }
    }
    /// Rank and the transform's accuracy do not depend on covariate units.
    /// Unscaled, a `1e-12`-scale independent column sits below the relative
    /// cutoff next to a `1e4`-scale one and is dropped, and `X[rows] · T`
    /// drifts from orthonormal with the age/age² conditioning.
    #[test]
    fn covariate_transform_is_invariant_to_column_units() {
        let n = 400usize;
        let mut unit = Array2::<f64>::zeros((n, 3));
        let mut wide = Array2::<f64>::zeros((n, 3));
        let mut age = Array2::<f64>::zeros((n, 4));
        for i in 0..n {
            let w = ((i * 7) % 13) as f64 / 13.0 - 0.5;
            let z = ((i * 5) % 11) as f64 / 11.0 - 0.5;
            unit[[i, 0]] = 1.0;
            unit[[i, 1]] = w;
            unit[[i, 2]] = z;
            wide[[i, 0]] = 1.0;
            wide[[i, 1]] = 1e4 * w;
            wide[[i, 2]] = 1e-12 * z;
            let years = 40.0 + 40.0 * (((i * 37) % 101) as f64 / 101.0);
            age[[i, 0]] = 1.0;
            age[[i, 1]] = years;
            age[[i, 2]] = years * years;
            age[[i, 3]] = years * years * years;
        }
        let rows: Vec<usize> = (0..n).collect();
        let fit = |design: &Array2<f64>| {
            let columns: Vec<usize> = (0..design.ncols()).collect();
            QtCovariateTransform::fit(design, &rows, &columns).expect("transform")
        };
        assert_eq!(fit(&unit).rank(), 3);
        assert_eq!(fit(&wide).rank(), 3, "a column's units must not drop it");

        let q = fit(&age).basis_on(&age, &rows);
        let gram = q.t().dot(&q);
        let worst = gram
            .indexed_iter()
            .map(|((r, c), value)| (value - if r == c { 1.0 } else { 0.0 }).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst < 1e-10,
            "age/age²/age³ basis is off orthonormal by {worst:e}"
        );
    }

    #[test]
    fn residuals_intercept_only_are_standardized_in_local_order() {
        // Intercept-only design: residuals are y - mean(y), then standardized.
        let covariates = Array2::ones((5, 1));
        let values = [1.0, 2.0, 3.0, 4.0, 5.0];
        let valid = [0usize, 1, 2, 3, 4];

        let fit = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &covariates,
            &values,
            &valid,
            "qt",
            "pop",
        )
        .expect("residuals should compute");

        assert_eq!(fit.values.len(), valid.len());
        // Standardized residuals must be centered and unit-scaled (ddof = 1).
        assert!(fit.values.mean().unwrap().abs() < 1e-12);
        assert!((fit.values.std(1.0) - 1.0).abs() < 1e-12);
        // Order is preserved: the smallest input maps to the smallest residual.
        assert!(fit.values[0] < fit.values[4]);
        assert!(fit.values.iter().all(|r| r.is_finite()));
        assert!((fit.scale - Array1::from(values.to_vec()).std(1.0)).abs() < 1e-12);
    }
    #[test]
    fn residuals_error_on_empty_valid_samples() {
        let covariates = Array2::ones((3, 1));
        let result = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &covariates,
            &[],
            &[],
            "qt",
            "pop",
        );
        assert!(result.is_err(), "empty valid sample set must be an error");
    }

    /// A design with at least as many columns as fit samples, `[1, z_1, …]`
    /// with independent `z`.
    fn wide_design(n: usize, k: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, k), |(i, j)| {
            if j == 0 {
                1.0
            } else {
                ((i + 1) as f64 * (j + 1) as f64 * 0.7).sin()
            }
        })
    }

    /// No more fit samples than covariate columns: the thin `Q` has
    /// `min(n, k)` columns. The design spans every sample, so the residuals
    /// vanish, and the kernel's residual-df check drops the pair later.
    #[test]
    fn residuals_with_no_more_samples_than_covariates_vanish() {
        for (n, k) in [(5, 8), (5, 5)] {
            let design = wide_design(n, k);
            let values: Vec<f64> = (0..n).map(|i| (i % 3) as f64 + 0.25 * i as f64).collect();
            let rows: Vec<usize> = (0..n).collect();
            let fit = compute_ancestry_specific_residuals(
                &qt_test_processor(false),
                &design,
                &values,
                &rows,
                "qt",
                "pop",
            )
            .unwrap_or_else(|e| panic!("n = {n}, k = {k}: {e}"));
            assert_eq!(fit.transform.rank(), n, "n = {n}, k = {k}");
            assert!(
                fit.values.iter().all(|r| r.abs() < 1e-10),
                "n = {n}, k = {k}: {:?}",
                fit.values
            );
            assert!((fit.scale - 1.0).abs() < 1e-12);
        }
    }

    /// A LOCO refit on fewer cohort rows than kept columns still gives an
    /// orthonormal basis, of rank `n`.
    #[test]
    fn a_transform_fit_on_fewer_rows_than_columns_is_orthonormal() {
        let design = wide_design(12, 8);
        let rows = [0usize, 2, 3, 7, 11];
        let columns: Vec<usize> = (0..8).collect();
        let transform = QtCovariateTransform::fit(&design, &rows, &columns).expect("fit");
        assert_eq!(transform.rank(), rows.len());
        let q = transform.basis_on(&design, &rows);
        let gram = q.t().dot(&q);
        for ((r, c), value) in gram.indexed_iter() {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!((value - expected).abs() < 1e-10, "QᵀQ[{r},{c}] = {value}");
        }
    }

    #[test]
    fn residuals_constant_phenotype_yields_finite_zeros() {
        // A constant response has zero residual variance; the function must not
        // divide by ~0 and must return finite (unstandardized) residuals.
        let covariates = Array2::ones((4, 1));
        let values = [2.0, 2.0, 2.0, 2.0];
        let valid = [0usize, 1, 2, 3];

        let fit = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &covariates,
            &values,
            &valid,
            "qt",
            "pop",
        )
        .expect("residuals should compute");

        assert_eq!(fit.values.len(), 4);
        assert!(fit.values.iter().all(|r| r.is_finite()));
        assert!(fit.values.iter().all(|r| r.abs() < 1e-12));
        assert!((fit.scale - 1.0).abs() < 1e-12);
    }

    #[test]
    fn residuals_index_covariates_by_master_sample() {
        // Master-indexed covariate contract: only the rows referenced by
        // `valid_ancestry_samples` participate. Build a perfectly linear
        // relationship on those rows so an exact OLS fit drives residuals to
        // zero. If covariates were read by local index instead of master
        // index, the fit would be wrong and residuals would be non-zero.
        let mut covariates = Array2::ones((5, 2));
        let master_col1 = [100.0, 10.0, 100.0, 20.0, 30.0];
        for (row, &c) in master_col1.iter().enumerate() {
            covariates[[row, 1]] = c;
        }
        let valid = [1usize, 3, 4];
        // y = 5 + 2 * covariate, evaluated at master rows 1, 3, 4.
        let values: Vec<f64> = valid.iter().map(|&m| 5.0 + 2.0 * master_col1[m]).collect();

        let fit = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &covariates,
            &values,
            &valid,
            "qt",
            "pop",
        )
        .expect("residuals should compute");

        assert_eq!(fit.values.len(), valid.len());
        assert!(
            fit.values.iter().all(|r| r.abs() < 1e-6),
            "exact linear fit on master-indexed covariates must residualize to ~0, got {:?}",
            fit.values
        );
    }
    /// REGENIE reports QT betas in covariate-residual phenotype units per
    /// allele copy. Empiroar standardizes residuals to unit variance for the
    /// association kernel; multiplying the slope by `scale` restores
    /// REGENIE-compatible units while leaving p-values unchanged.
    #[test]
    fn qt_beta_rescale_matches_regenie_phenotype_units() {
        let covariates = Array2::ones((200, 1));
        let mut phenotype_values = Vec::with_capacity(200);
        for i in 0..200 {
            phenotype_values.push(150.0 + (i as f64) * 0.37 + ((i as f64) * 0.11).sin() * 4.0);
        }
        let valid: Vec<usize> = (0..200).collect();

        let fit = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &covariates,
            &phenotype_values,
            &valid,
            "height",
            "EUR",
        )
        .expect("residual fit");

        let mut genotypes = Vec::with_capacity(200);
        for i in 0..200 {
            genotypes.push((i % 3) as f64);
        }

        let ols_beta = |y: &[f64], g: &[f64]| -> f64 {
            let n = y.len() as f64;
            let (mut sg, mut sy, mut sgg, mut sgy) = (0.0, 0.0, 0.0, 0.0);
            for (&gi, &yi) in g.iter().zip(y) {
                sg += gi;
                sy += yi;
                sgg += gi * gi;
                sgy += gi * yi;
            }
            let mg = sg / n;
            let my = sy / n;
            let s_gg = sgg - n * mg * mg;
            let s_gy = sgy - n * mg * my;
            s_gy / s_gg
        };

        let standardized_y: Vec<f64> = fit.values.iter().copied().collect();
        let beta_std = ols_beta(&standardized_y, &genotypes);
        let beta_empiroar_reported = beta_std * fit.scale;

        let mut covariate_residuals = Vec::with_capacity(200);
        for &y in &phenotype_values {
            covariate_residuals.push(y - phenotype_values.iter().sum::<f64>() / 200.0);
        }
        let beta_regenie_units = ols_beta(&covariate_residuals, &genotypes);

        assert!(
            (beta_empiroar_reported - beta_regenie_units).abs() < 1e-10,
            "reported beta should match OLS on covariate residuals: empiroar={beta_empiroar_reported:.12e} regenie_units={beta_regenie_units:.12e} scale={}",
            fit.scale
        );
        assert!(
            (beta_std - beta_regenie_units / fit.scale).abs() < 1e-10,
            "pre-rescale beta should be regenie beta / sigma_resid"
        );
        let mean_resid = covariate_residuals.iter().sum::<f64>() / covariate_residuals.len() as f64;
        let resid_var = covariate_residuals
            .iter()
            .map(|r| {
                let d = r - mean_resid;
                d * d
            })
            .sum::<f64>()
            / (covariate_residuals.len() as f64 - 1.0);
        let resid_std = resid_var.sqrt();
        assert!(
            (fit.scale - resid_std).abs() < 1e-10,
            "scale must equal covariate-residual sample SD"
        );
    }

    #[test]
    fn qt_beta_rescale_preserves_p_value() {
        let covariates = Array2::ones((80, 1));
        let phenotype_values: Vec<f64> = (0..80)
            .map(|i| 20.0 + (i as f64) * 0.5 + ((i as f64) * 0.3).cos())
            .collect();
        let valid: Vec<usize> = (0..80).collect();
        let fit = compute_ancestry_specific_residuals(
            &qt_test_processor(false),
            &covariates,
            &phenotype_values,
            &valid,
            "trait",
            "pop",
        )
        .expect("residual fit");

        let genotypes: Vec<f64> = (0..80).map(|i| (i % 3) as f64).collect();
        let y: Vec<f64> = fit.values.iter().copied().collect();

        let n = y.len() as f64;
        let (mut sg, mut sy, mut sgg, mut sgy, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (&g, &yi) in genotypes.iter().zip(&y) {
            sg += g;
            sy += yi;
            sgg += g * g;
            sgy += g * yi;
            syy += yi * yi;
        }
        let mg = sg / n;
        let my = sy / n;
        let s_gg = sgg - n * mg * mg;
        let s_gy = sgy - n * mg * my;
        let s_yy = syy - n * my * my;
        let beta_std = s_gy / s_gg;
        let rss = (s_yy - s_gy * s_gy / s_gg).max(0.0);
        let se_std = (rss / ((n - 2.0) * s_gg)).sqrt();
        let z_std = (beta_std / se_std).abs();
        let p_std = libm::erfc(z_std / std::f64::consts::SQRT_2);

        let beta_reported = beta_std * fit.scale;
        let se_reported = se_std * fit.scale;
        let z_reported = (beta_reported / se_reported).abs();
        let p_reported = libm::erfc(z_reported / std::f64::consts::SQRT_2);

        assert!(
            (p_std - p_reported).abs() < 1e-15,
            "rescaling beta and SE must leave Wald p unchanged"
        );
    }
}
