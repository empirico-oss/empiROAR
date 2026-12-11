//! Reusable score, SPA, Firth, and quantitative projection state.
//!
//! These types are the per-phenotype payloads and per-worker scratch the
//! score, SPA, Firth, and quantitative paths share. Identity and algorithms
//! stay in those paths.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use croaring::Bitmap;
use ndarray::{Array1, Array2};

use super::quantitative::QtCovariateTransform;
use crate::eligible_cohort::PhenotypeEligibleCohort;
use empiroar_core::genotype_orientation::HarmonizationCoding;

/// `master_to_projection` entry of a master sample outside the projection.
pub(crate) const NOT_IN_PROJECTION: u32 = u32::MAX;

/// The covariate rows one projection regresses on and the samples it keeps.
/// Projections of a sample set that keep the same samples on the same
/// columns share one design. Phenotypes whose missingness or LOCO coverage
/// leaves different samples get designs, and master maps, of their own.
#[derive(Debug)]
pub(crate) struct ProjectionDesign {
    /// The kept samples' rows of the kept columns, row-major, in projection
    /// order. SPA's BLAS product reads the same matrix.
    rows: Array2<f64>,
    kept_columns: Option<Vec<usize>>,
    sample_indices: Vec<usize>,
    /// Master index to position in `sample_indices`, or [`NOT_IN_PROJECTION`].
    master_to_projection: Vec<u32>,
}

/// Row-major covariate rows indexed by master sample, as the quantitative
/// carrier walk reads them.
#[derive(Clone, Copy)]
pub(crate) struct RowsByMaster<'a> {
    rows: &'a [f64],
    n_covars: usize,
}

impl<'a> RowsByMaster<'a> {
    /// `covariates` must be row-major with one row per master sample.
    pub(crate) fn new(covariates: &'a Array2<f64>, n_master: usize) -> Result<Self, String> {
        if covariates.nrows() != n_master {
            return Err(format!(
                "covariate matrix has {} rows and the master sample list has {}",
                covariates.nrows(),
                n_master
            ));
        }
        let rows = covariates
            .as_slice()
            .ok_or("covariate matrix is not row-major")?;
        Ok(Self {
            rows,
            n_covars: covariates.ncols(),
        })
    }

    pub(crate) fn n_covars(self) -> usize {
        self.n_covars
    }

    #[inline(always)]
    pub(crate) fn master_row(self, master_idx: usize) -> &'a [f64] {
        let start = master_idx * self.n_covars;
        &self.rows[start..start + self.n_covars]
    }
}

impl ProjectionDesign {
    fn new(
        covariates: &Array2<f64>,
        kept_columns: Option<&[usize]>,
        sample_indices: &[usize],
    ) -> Self {
        let columns: Vec<usize> = match kept_columns {
            Some(kept) => kept.to_vec(),
            None => (0..covariates.ncols()).collect(),
        };
        let rows = Array2::from_shape_fn(
            (sample_indices.len(), columns.len()),
            |(position, column)| covariates[[sample_indices[position], columns[column]]],
        );
        let mut master_to_projection = vec![NOT_IN_PROJECTION; covariates.nrows()];
        for (position, &master_idx) in sample_indices.iter().enumerate() {
            master_to_projection[master_idx] = position as u32;
        }
        Self {
            rows,
            kept_columns: kept_columns.map(<[usize]>::to_vec),
            sample_indices: sample_indices.to_vec(),
            master_to_projection,
        }
    }

    fn keeps(&self, kept_columns: Option<&[usize]>, sample_indices: &[usize]) -> bool {
        self.kept_columns.as_deref() == kept_columns && self.sample_indices == sample_indices
    }

    #[inline]
    pub(super) fn n_covars(&self) -> usize {
        self.rows.ncols()
    }

    /// Row `p` is the covariate row of projection position `p`.
    #[inline]
    pub(super) fn rows(&self) -> &[f64] {
        self.rows
            .as_slice()
            .expect("projection design rows are row-major")
    }

    pub(super) fn sample_indices(&self) -> &[usize] {
        &self.sample_indices
    }

    pub(super) fn master_to_projection(&self) -> &[u32] {
        &self.master_to_projection
    }

    /// The rows as a matrix, for BLAS products.
    pub(super) fn matrix(&self) -> &Array2<f64> {
        &self.rows
    }
}

#[cfg(test)]
impl ProjectionDesign {
    /// The covariate row of the sample at `master_idx`, which must be kept.
    pub(crate) fn row_of(&self, master_idx: usize) -> &[f64] {
        let n_covars = self.n_covars();
        let start = self.master_to_projection[master_idx] as usize * n_covars;
        &self.rows()[start..start + n_covars]
    }

    /// A full design over master rows `rows` scattered to `sample_indices`,
    /// among `max(sample_indices) + 1` master samples whose other rows are
    /// NaN, so a row gathered from the wrong master poisons the result.
    pub(crate) fn for_test(rows: Array2<f64>, sample_indices: Vec<usize>) -> Arc<Self> {
        assert_eq!(rows.nrows(), sample_indices.len());
        let n_master = sample_indices.iter().max().map_or(0, |max| max + 1);
        let mut covariates = Array2::<f64>::from_elem((n_master, rows.ncols()), f64::NAN);
        for (row, &master_idx) in rows.outer_iter().zip(&sample_indices) {
            covariates.row_mut(master_idx).assign(&row);
        }
        Arc::new(Self::new(&covariates, None, &sample_indices))
    }
}

#[cfg(test)]
impl PrecomputedProjection {
    /// A projection over [`ProjectionDesign::for_test`]`(rows, sample_indices)`
    /// carrying a null fit's per-position `weights` and `residuals`, with
    /// master-space `cases`. `inv_xtwx` and `xtr` are computed from them, and
    /// the nonzero-weight gate is derived from `weights` as production
    /// derives it, so a position of weight 0 is gated out. `rows` must have
    /// full column rank on the usable weights.
    pub(crate) fn for_test(
        rows: Array2<f64>,
        sample_indices: Vec<usize>,
        weights: Array1<f64>,
        residuals: Array1<f64>,
        cases: Bitmap,
    ) -> Self {
        use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
        use ndarray_linalg::Inverse;
        let n_samples = sample_indices.len();
        let weighted_rows = &rows * &weights.view().insert_axis(ndarray::Axis(1));
        let inv_xtwx = rows
            .t()
            .dot(&weighted_rows)
            .inv()
            .expect("test covariate rows have full column rank");
        let xtr = rows.t().dot(&residuals);
        let nonzero_weight_mask =
            super::score_path::build_nonzero_weight_mask(&sample_indices, weights.as_slice());
        let samples: Bitmap = sample_indices.iter().map(|&i| i as u32).collect();
        let cohort = PhenotypeEligibleCohort::build(samples.clone(), None, |_, _| {});
        let design = ProjectionDesign::for_test(rows, sample_indices);
        let n_master = design.master_to_projection().len() as u32;
        Self {
            design,
            residuals,
            weights,
            inv_xtwx,
            xtr,
            n_samples,
            projection_samples_bitmap: samples,
            gate_is_full: cohort.nonzero_weight_gate_is_full(&nonzero_weight_mask),
            nonzero_weight_mask,
            cohort,
            phenotype_cases: cases,
            harmonization_coding: HarmonizationCoding::new(
                DatasetGenotypeCoding::STANDARD,
                n_master,
            ),
            firth: Err(super::firth_path::FirthNullError::NotPrecomputed),
        }
    }
}

/// One projection and variant of [`assert_reused_scratch_matches_fresh`].
#[cfg(test)]
struct ReuseStep {
    case: &'static str,
    n_covars: usize,
    n_samples: usize,
    hets: &'static [u32],
    alt_homs: &'static [u32],
    missings: &'static [u32],
    /// A kept sample the null fit gives weight 0, so the gate leaves it out.
    gated_out: Option<u32>,
}

#[cfg(test)]
impl ReuseStep {
    const fn new(
        case: &'static str,
        (n_covars, n_samples): (usize, usize),
        hets: &'static [u32],
        alt_homs: &'static [u32],
    ) -> Self {
        Self {
            case,
            n_covars,
            n_samples,
            hets,
            alt_homs,
            missings: &[],
            gated_out: None,
        }
    }

    /// Samples `0..n` on the columns `t^j`, `t = i / 2 - 1`, cases `0..3`.
    /// Sample `i` has null probability `mu = 0.3 + 0.1 (i mod 4)`, residual
    /// `y - mu` and weight `mu (1 - mu)`; a gated sample is fitted exactly
    /// (`mu = y`), so its weight and residual are 0.
    fn projection(&self) -> PrecomputedProjection {
        let rows = Array2::from_shape_fn((self.n_samples, self.n_covars), |(i, j)| {
            (0.5 * i as f64 - 1.0).powi(j as i32)
        });
        let cases = Bitmap::of(&[0, 1, 2]);
        let y = |i: usize| f64::from(u8::from(cases.contains(i as u32)));
        let mu = |i: usize| match self.gated_out == Some(i as u32) {
            true => y(i),
            false => 0.3 + 0.1 * (i % 4) as f64,
        };
        let weights = Array1::from_shape_fn(self.n_samples, |i| mu(i) * (1.0 - mu(i)));
        let residuals = Array1::from_shape_fn(self.n_samples, |i| y(i) - mu(i));
        PrecomputedProjection::for_test(
            rows,
            (0..self.n_samples).collect(),
            weights,
            residuals,
            cases,
        )
    }

    fn variant(&self) -> empiroar_core::genetic_utils::ETXRoaringGenotype {
        empiroar_core::genetic_utils::ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            Bitmap::of(self.hets),
            Bitmap::of(self.alt_homs),
            Bitmap::of(self.missings),
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        )
    }
}

/// Each step changes the covariate count, the cohort size, the variant's
/// orientation or missingness, or the weight gate from the step before it.
#[cfg(test)]
const REUSE_STEPS: [ReuseStep; 7] = [
    ReuseStep::new("rare ALT hom", (3, 6), &[1], &[5]),
    ReuseStep::new("covariate count only", (2, 6), &[1], &[5]),
    ReuseStep::new("cohort size only", (2, 4), &[1], &[3]),
    ReuseStep::new("ALT major", (3, 6), &[0, 1], &[2, 3, 4]),
    ReuseStep {
        missings: &[3],
        ..ReuseStep::new("missing call", (3, 6), &[1], &[5])
    },
    ReuseStep {
        gated_out: Some(4),
        ..ReuseStep::new("gated carrier", (3, 6), &[1, 4], &[5])
    },
    ReuseStep::new("narrower and smaller", (2, 4), &[1], &[3]),
];

/// Runs `step` on one scratch over [`REUSE_STEPS`] and requires each result
/// to equal a fresh scratch's.
#[cfg(test)]
pub(crate) fn assert_reused_scratch_matches_fresh<S: Default, T: PartialEq + std::fmt::Debug>(
    mut step: impl FnMut(
        &PrecomputedProjection,
        &empiroar_core::genetic_utils::ETXRoaringGenotype,
        &mut S,
    ) -> T,
) {
    let mut reused = S::default();
    for reuse in &REUSE_STEPS {
        let (projection, variant) = (reuse.projection(), reuse.variant());
        let expected = step(&projection, &variant, &mut S::default());
        assert_eq!(
            step(&projection, &variant, &mut reused),
            expected,
            "{} at p={} n={}",
            reuse.case,
            reuse.n_covars,
            reuse.n_samples
        );
    }
}

/// The master index of projection position `position` in a gapped
/// fixture: masters 2, 5, 8, ..., so no kept sample's master index is its
/// position.
#[cfg(test)]
pub(crate) fn gapped_master(position: usize) -> usize {
    2 + 3 * position
}

/// [`gapped_master`] of every position in `positions`.
#[cfg(test)]
pub(crate) fn gapped_masters(positions: impl IntoIterator<Item = u32>) -> Bitmap {
    positions
        .into_iter()
        .map(|position| gapped_master(position as usize) as u32)
        .collect()
}

/// The designs of the live projections, by sample set. The entries are weak:
/// a design is freed with the last projection that holds it.
#[derive(Default)]
pub(crate) struct ProjectionDesigns(Mutex<HashMap<String, Vec<Weak<ProjectionDesign>>>>);

impl ProjectionDesigns {
    /// The live design of `sample_set_id` that keeps `sample_indices` on
    /// `kept_columns` of `covariates`, or a new one.
    pub(super) fn get_or_insert(
        &self,
        sample_set_id: &str,
        covariates: &Array2<f64>,
        kept_columns: Option<&[usize]>,
        sample_indices: &[usize],
    ) -> Arc<ProjectionDesign> {
        let mut by_set = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let designs = match by_set.get_mut(sample_set_id) {
            Some(designs) => designs,
            None => by_set.entry(sample_set_id.to_string()).or_default(),
        };
        designs.retain(|design| design.strong_count() > 0);
        if let Some(design) = designs
            .iter()
            .filter_map(Weak::upgrade)
            .find(|design| design.keeps(kept_columns, sample_indices))
        {
            return design;
        }
        let design = Arc::new(ProjectionDesign::new(
            covariates,
            kept_columns,
            sample_indices,
        ));
        designs.push(Arc::downgrade(&design));
        design
    }

    pub(super) fn clear_sample_set(&self, sample_set_id: &str) {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(sample_set_id);
    }
}

/// Precomputed projection matrices for efficient score test computation
///
/// This structure eliminates the O(V×P×N) nested loop bottleneck by precomputing
/// weighted covariate operations that only depend on phenotype/ancestry, not variants.
///
/// Performance impact: 26× faster covariate projections (8.77M → 337K ops per variant)
#[derive(Debug)]
pub(crate) struct PrecomputedProjection {
    /// Covariate rows and kept samples, shared with every projection of the
    /// sample set that keeps the same samples on the same columns.
    pub(super) design: Arc<ProjectionDesign>,

    /// Pre-filtered residuals for this phenotype/ancestry
    pub(super) residuals: Array1<f64>,

    /// Pre-filtered weights for this phenotype/ancestry  
    pub(super) weights: Array1<f64>,

    /// Precomputed (X'WX)^(-1) for coefficient calculation. Also used by the
    /// sparse Firth carrier solver as the logistic-null residualization
    /// projection matrix.
    pub(super) inv_xtwx: Array2<f64>,

    /// Precomputed X'r (covariate-transposed residuals) for carrier-only score correction.
    /// U = sum_carriers(g_i * r_i) - a_coeff' * xtr, where a_coeff = (X'WX)^(-1)X'Wg.
    pub(super) xtr: Array1<f64>,

    /// Total number of valid samples in this projection's dense set
    pub(super) n_samples: usize,

    /// Bitmap of sample indices used in projection (for efficient mean computation)
    pub(super) projection_samples_bitmap: Bitmap,

    /// Cached gate over samples with usable null-fit weight, defined by
    /// `score_path::MIN_USABLE_WEIGHT`. Samples below the floor are excluded
    /// from the score-test regression so cancellation in the score numerator
    /// and denominator does not bias the test statistic. Caching this mask
    /// eliminates O(n_samples) bitmap construction per phenotype/ancestry
    /// per block on the hot path.
    pub(super) nonzero_weight_mask: Bitmap,

    /// `true` iff `nonzero_weight_mask` covers the entire cohort, so
    /// `valid_raw ∩ nonzero_weight_mask == valid_raw` is a no-op for every
    /// variant. Computed once at projection-build time via
    /// [`PhenotypeEligibleCohort::nonzero_weight_gate_is_full`] and threaded
    /// into [`PhenotypeEligibleCohort::build_pair_bitmaps_into`] so the hot
    /// path can skip the cohort-sized AND in the common case (no samples
    /// with degenerate IRLS weights). When skipped, `valid_samples` is a
    /// verbatim clone of `valid_raw` and the cohort's container shape (run,
    /// after layout optimization) survives into the score-test inner loop.
    pub(super) gate_is_full: bool,

    /// Per-(sample_set, phenotype, chromosome) eligible cohort. Captures
    /// `master ∩ ancestry ∩ loco − phenotype.missing` (LOCO-aware when LOCO
    /// is loaded) and exposes the `intersect_variant` /
    /// `intersect_variant_count_only` / `build_pair_bitmaps_into` seam
    /// consumed by both the per-row score-test fan-out and the per-variant
    /// Firth-reprocess fan-out. Cached here so neither caller rebuilds it
    /// per variant.
    ///
    /// Stored in master sample-index space. Keeping cohort/variant bitmaps
    /// in the same universe avoids per-block remap work while preserving
    /// vectorized bitmap intersections in the hot path.
    pub(super) cohort: PhenotypeEligibleCohort,

    /// Phenotype-cases bitmap in master sample-index space. Cached once
    /// per `(phenotype, sample set)` so the score and Firth paths do not
    /// rebuild it per variant.
    pub(super) phenotype_cases: Bitmap,

    /// Hoisted harmonization seam for this projection's master universe.
    pub(super) harmonization_coding: HarmonizationCoding,

    /// The pair's Firth null state on these samples, gathered when the
    /// projection is built, or why there is none. Read it with
    /// [`Self::firth_null`].
    pub(super) firth: Result<super::firth_path::FirthNull, super::firth_path::FirthNullError>,
}

/// Per-trait quantitative state for one `(phenotype_id, sample_set_id)` on the
/// chromosomes it serves: every chromosome without LOCO, one with it.
///
/// The trait's adjusted response is not stored here. It is a column of its
/// `QtTraitGroup`, the one copy the carrier walk reads, with the cohort as
/// the membership bit of that column.
///
/// `transform` maps the master covariate rows of this cohort to its
/// orthonormal basis `Q`. The kernel projects covariates out of the genotype
/// (Frisch–Waugh–Lovell) as `Qᵀg = Tᵀ(Xᵀg)` without an O(N) scan. It is the
/// slice's transform unless a LOCO drop removed fit rows from the cohort.
/// Residual degrees of freedom are `n − rank − 1`: the genotype is one more
/// fitted parameter than the columns of Q.
///
/// `q_y` is `Qᵀ y'` after the LOCO subtraction, and `sum_yy` is
/// `‖y'‖² − ‖q_y‖²`. Both are pack-constant. A LOCO offset or a cohort that
/// is a subset of the residual-fit rows leaves `Qᵀ y' ≠ 0`, so the slope
/// must subtract `(Qᵀ g) · q_y` from the carrier `Σgy`.
#[derive(Debug)]
pub(crate) struct QtPrecomputedPack {
    pub(super) phenotype_id: String,
    pub(super) cohort: PhenotypeEligibleCohort,
    pub(super) sum_yy: f64,
    pub(super) q_y: Vec<f64>,
    pub(super) transform: Arc<QtCovariateTransform>,
    pub(super) residual_scale: f64,
}

/// One `(phenotype_id, sample_set_id)` residual fit, kept for the slice.
#[derive(Debug, Clone)]
pub(crate) struct QtAncestryResidual {
    pub(super) residuals: Array1<f64>,
    /// Standard deviation of covariate-adjusted residuals in original phenotype
    /// units (ddof = 1). Association betas are computed on unit-variance
    /// residuals and multiplied by this factor when reported.
    pub(super) residual_scale: f64,
    /// The covariate basis on `fit_rows`. Packs whose cohort keeps every fit
    /// row share it.
    pub(super) covariate_transform: Arc<QtCovariateTransform>,
    /// Master indices of the residual-fit rows, in fit order. A later
    /// phenotype-eligible cohort may be a subset.
    pub(super) fit_rows: Vec<usize>,
    pub(super) qt_present: Bitmap,
}

/// Per-worker-thread reusable scratch shared across the binary score test
/// and the SPA correction. Centralising both paths' buffers on one struct
/// removes redundant carrier-bitmap intersection and the per-SPA-variant
/// rebuild of `xtwg`, `alpha`, and the filtered carrier bitmaps:
///
/// * The score path fills `het_bitmap`, `hom_bitmap`, `missing_bitmap`,
///   `xtwg`, and `alpha`. On ALT-major, SPA does not walk `hom_bitmap` as
///   the hom carrier set: it builds `spa_rare_homs` as
///   `valid_samples \ (hets ∪ ALT homs ∪ missing)` and walks that. The
///   caller ALT score is kept for the headline beta.
/// * SPA additionally fills `carrier_gmod`, `carrier_phat`, and `x_alpha`
///   for its own carrier-only CGF inner loop; these stay empty/unused for
///   pure score / Firth variants.
///
/// Lifetime: a single thread-local cell holds one instance per worker. The
/// score test always runs first for a given variant, then SPA reads what it
/// wrote in the same function (`run_streamlined_score_test` via
/// `maybe_apply_spa_correction`), so
/// data persists across the score → SPA boundary on the same worker thread
/// without an explicit borrow hand-off.
#[derive(Debug, Default)]
pub(crate) struct BinaryRegressionScratch {
    /// `variant.hets ∩ valid_samples`. Filled inside
    /// `compute_carrier_score_with_scratch` (bitmap intersection with
    /// `valid_samples`) and consumed by SPA without recomputing.
    pub(super) het_bitmap: Bitmap,
    /// `variant.encoded_homs ∩ valid_samples`. ALT homs, not the rare-hom
    /// set SPA walks on an ALT-major variant.
    pub(super) hom_bitmap: Bitmap,
    /// `variant.missings ∩ valid_samples`.
    pub(super) missing_bitmap: Bitmap,
    /// `xtwg = sum_carrier(w_i * g_i * x_i)`. Filled and read only by the
    /// score test; SPA gets its covariate adjustment through `alpha`.
    pub(super) xtwg: Vec<f64>,
    /// `alpha = (X' W X)^{-1} * xtwg`. Filled by the score test's final
    /// linear-algebra step; SPA reads it directly when computing
    /// `x_alpha = X · alpha` via BLAS gemv.
    pub(super) alpha: Vec<f64>,
    /// SPA-only: per-carrier residualized genotype `gmod_i = g_i - x_iᵀ alpha`.
    pub(super) carrier_gmod: Vec<f64>,
    /// SPA-only: per-carrier null-fit probability `mu_i`.
    pub(super) carrier_phat: Vec<f64>,
    /// SPA-only: per-sample `x_iᵀ alpha`, materialized via one BLAS gemv.
    ///
    /// After an ALT-major SPA recode this buffer holds `2 − Xα`, so
    /// `g' − x_alpha` is the minor-coded residual. Score does not read it.
    pub(super) x_alpha: Vec<f64>,
    /// SPA-only: REF homozygotes inside the tested cohort when stored ALT is
    /// major. Reused so the complement does not allocate a bitmap per variant.
    /// Score and Firth do not read it.
    pub(super) spa_rare_homs: croaring::Bitmap,
    /// Indices copied out of `spa_rare_homs` before the carrier walk, which
    /// mutably borrows the rest of this scratch.
    pub(super) spa_rare_hom_indices: Vec<u32>,
    /// Written from the score function's `flipped` argument. SPA does not
    /// read it; it is not the SPA minor-allele flip. Harmonization does not
    /// recode a cohort to the minor allele.
    pub(super) minor_allele_genotype_recoded: bool,
}

impl BinaryRegressionScratch {
    /// Ensure `xtwg` is a zeroed buffer of size `n_covars`. Called at the
    /// top of every score-test invocation.
    #[inline]
    pub(super) fn reset_xtwg(&mut self, n_covars: usize) {
        zero_fill(&mut self.xtwg, n_covars);
    }

    /// Copy the `alpha` vector that the score test just computed into the
    /// scratch's reusable buffer so SPA can read it without re-doing the
    /// `inv(X'WX) · xtwg` matvec.
    #[inline]
    pub(super) fn store_alpha(&mut self, alpha: &[f64]) {
        if self.alpha.len() != alpha.len() {
            self.alpha.resize(alpha.len(), 0.0);
        }
        self.alpha.copy_from_slice(alpha);
    }

    /// Size SPA's per-sample `x_alpha` buffer to the current projection.
    /// Called once per SPA correction. The contents are unspecified: the
    /// caller overwrites all of `x_alpha[..n_samples]` before reading it.
    #[inline]
    pub(super) fn size_x_alpha(&mut self, n_samples: usize) {
        self.x_alpha.resize(n_samples, 0.0);
    }
}

/// `n` zeros in `buffer`. `Vec::resize` alone keeps the old prefix, so a
/// scratch reused across covariate counts would start from stale sums.
#[inline]
pub(super) fn zero_fill(buffer: &mut Vec<f64>, n: usize) {
    buffer.clear();
    buffer.resize(n, 0.0);
}

thread_local! {
    /// Per-thread reusable allocation pool for score+SPA carrier scratch.
    /// `run_streamlined_score_test` borrows this once per pair and passes
    /// `&mut BinaryRegressionScratch` explicitly into score and SPA.
    pub(crate) static BINARY_REGRESSION_SCRATCH: RefCell<BinaryRegressionScratch>
        = RefCell::new(BinaryRegressionScratch::default());
}

#[derive(Debug, Default)]
pub(crate) struct FirthCarrierScratch {
    pub(super) raw_genotype: Vec<f64>,
    pub(super) xtwg: Vec<f64>,
    pub(super) a_coeff: Vec<f64>,
    /// Rare REF homozygotes when stored ALT is major. Reused across variants
    /// so the complement does not allocate a bitmap per row.
    pub(super) rare_homs: croaring::Bitmap,
    /// Indices copied out of `rare_homs` before the carrier push, which
    /// mutably borrows the rest of this scratch.
    pub(super) rare_hom_indices: Vec<u32>,
    pub(super) carrier_g: Vec<f64>,
    pub(super) carrier_y: Vec<f64>,
    pub(super) carrier_offset: Vec<f64>,
    /// Carrier covariate rows, row-major `c x n_covars`. Populated by the
    /// sparse carrier builder and consumed by the sparse Firth solver.
    pub(super) carrier_x: Vec<f64>,
    /// Logistic-null IRLS weight for each carrier (`projection.weights`), used to
    /// build the carrier block of the residualization projection `X'W g`.
    pub(super) carrier_w0: Vec<f64>,
    /// Non-carrier deviance at beta = 0 for the dense residualized path.
    /// Filled by `build_dense_residualized_inputs` and consumed by `fit_snp`.
    pub(super) dense_dev_non_carriers: f64,
    /// The sparse builder fitted the rare allele (`g' = 2 - g` on carriers)
    /// because stored ALT was major on this projection. The caller negates
    /// beta once so the emitted effect stays per copy of stored ALT.
    pub(super) fitted_minor_allele: bool,
}

impl FirthCarrierScratch {
    /// Prepare the scratch for one variant on a projection of `n_samples`
    /// rows and `n_covars` columns. After the call:
    /// * `xtwg` holds `n_covars` zeros;
    /// * `raw_genotype` is sized to `n_samples` and `a_coeff` to `n_covars`,
    ///   with unspecified contents: the dense builder zero-fills
    ///   `raw_genotype` and `mat_vec_mul_into` assigns every `a_coeff` slot
    ///   before either is read, and the sparse builder reads neither;
    /// * the carrier vectors (`carrier_g`, `carrier_y`, `carrier_offset`,
    ///   `carrier_x`, `carrier_w0`), `rare_homs` and `rare_hom_indices` are
    ///   empty, and `fitted_minor_allele` is false;
    /// * `dense_dev_non_carriers` is untouched; the dense builder assigns it.
    #[inline]
    pub(super) fn ensure_sizes(&mut self, n_samples: usize, n_covars: usize) {
        if self.raw_genotype.len() != n_samples {
            self.raw_genotype.resize(n_samples, 0.0);
        }
        zero_fill(&mut self.xtwg, n_covars);
        if self.a_coeff.len() != n_covars {
            self.a_coeff.resize(n_covars, 0.0);
        }
        self.carrier_g.clear();
        self.rare_homs.clear();
        self.rare_hom_indices.clear();
        self.fitted_minor_allele = false;
        self.carrier_y.clear();
        self.carrier_offset.clear();
        self.carrier_x.clear();
        self.carrier_w0.clear();
    }
}

#[cfg(test)]
mod projection_design_tests {
    use std::sync::Arc;

    use ndarray::Array2;

    use super::{ProjectionDesign, ProjectionDesigns, RowsByMaster, NOT_IN_PROJECTION};

    /// Row `i` is `[i, 10 + i, 20 + i]`.
    fn covariates(n_master: usize) -> Array2<f64> {
        Array2::from_shape_fn((n_master, 3), |(i, j)| (10 * j + i) as f64)
    }

    /// The map stores the position in `sample_indices`, the index into the
    /// compacted `weights` and `residuals`, never a null-fit dense index.
    /// Absent master samples are not in the projection.
    #[test]
    fn the_master_map_holds_projection_positions() {
        let design = ProjectionDesign::new(&covariates(20), None, &[3, 9, 14]);
        let map = design.master_to_projection();
        assert_eq!(map.len(), 20);
        assert_eq!((map[3], map[9], map[14]), (0, 1, 2));
        let absent = (0..20).filter(|i| ![3, 9, 14].contains(i));
        assert!(absent.into_iter().all(|i| map[i] == NOT_IN_PROJECTION));
    }

    /// Every design holds its kept samples' rows of its kept columns, in
    /// projection order: one compact copy per design, not one row per master
    /// sample.
    #[test]
    fn a_design_holds_only_its_kept_rows_in_projection_order() {
        let matrix = covariates(6);
        let full = ProjectionDesign::new(&matrix, None, &[1, 4]);
        let reduced = ProjectionDesign::new(&matrix, Some(&[0, 2]), &[1, 4]);

        assert_eq!(full.row_of(4), [4.0, 14.0, 24.0]);
        assert_eq!(
            full.matrix(),
            Array2::from_shape_vec((2, 3), vec![1.0, 11.0, 21.0, 4.0, 14.0, 24.0]).unwrap()
        );
        assert_eq!(reduced.n_covars(), 2);
        assert_eq!(reduced.row_of(1), [1.0, 21.0]);
        assert_eq!(reduced.row_of(4), [4.0, 24.0]);
        assert_eq!(
            reduced.matrix(),
            Array2::from_shape_vec((2, 2), vec![1.0, 21.0, 4.0, 24.0]).unwrap()
        );
    }

    /// A master row view needs one row-major row per master sample.
    #[test]
    fn a_master_row_view_refuses_a_short_or_column_major_matrix() {
        let matrix = covariates(6);
        assert!(RowsByMaster::new(&matrix, 6).is_ok());
        let short = RowsByMaster::new(&matrix, 7).err().expect("a short matrix");
        assert!(short.contains("6 rows"), "{short}");
        let column_major =
            Array2::from_shape_fn(ndarray::ShapeBuilder::f((6, 3)), |(i, j)| matrix[[i, j]]);
        assert!(!column_major.is_standard_layout());
        let error = RowsByMaster::new(&column_major, 6)
            .err()
            .expect("a column-major matrix");
        assert!(error.contains("not row-major"), "{error}");
    }

    /// One design per sample set and kept samples and columns, while a
    /// projection holds it.
    #[test]
    fn designs_are_shared_per_sample_set_and_freed_with_their_projections() {
        let matrix = covariates(6);
        let designs = ProjectionDesigns::default();
        let first = designs.get_or_insert("pop1", &matrix, None, &[0, 2]);

        assert!(Arc::ptr_eq(
            &first,
            &designs.get_or_insert("pop1", &matrix, None, &[0, 2])
        ));
        for other in [
            designs.get_or_insert("pop2", &matrix, None, &[0, 2]),
            designs.get_or_insert("pop1", &matrix, None, &[0, 3]),
            designs.get_or_insert("pop1", &matrix, Some(&[0, 1]), &[0, 2]),
        ] {
            assert!(!Arc::ptr_eq(&first, &other));
        }

        let freed = Arc::downgrade(&first);
        drop(first);
        assert!(freed.upgrade().is_none());
        let rebuilt = designs.get_or_insert("pop1", &matrix, None, &[0, 2]);
        designs.clear_sample_set("pop1");
        assert!(!Arc::ptr_eq(
            &rebuilt,
            &designs.get_or_insert("pop1", &matrix, None, &[0, 2])
        ));
    }
}
