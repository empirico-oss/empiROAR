//! Pass A: stream variant blocks and accumulate the sample×sample Gram.
//!
//! The Gram `G_raw = Σ_v x_v x_vᵀ` is accumulated with the `m`-independent
//! `sd0` normalizer (see `normalize.rs`). Because `x(Hail) = x(sd0)·sqrt(2/m)`
//! is a *global* scalar, the Hail-equivalent Gram is just `G_raw·(2/m)`, i.e.
//! `G_raw / (m/2)` — applied once after the post-filter variant count `m` is
//! known.
//!
//! Determinism: blocks are accumulated **sequentially in plan order** via a
//! `beta=1` GEMM into the running Gram. Float addition order is therefore
//! fixed run-to-run. The expensive per-block `B·Bᵀ` GEMM and the column decode
//! still run multi-threaded (BLAS / rayon), so the sequential outer loop costs
//! little while removing the parallel-reduce nondeterminism hazard.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::{BlockMetadata, ParquetGenotypeRepository};
use ndarray::linalg::general_mat_mul;
use ndarray::Array2;

use crate::entities::{MissingnessMode, PcaError};
use crate::normalize::{
    compute_variant_stats, fill_normalized_column_uninit, fill_observed_column, is_polymorphic,
};

/// Output of the Gram pass.
pub struct GramOutput {
    /// Hail-normalized sample×sample Gram (`n × n`), `1/√m` factor folded in.
    pub gram: Array2<f64>,
    /// Number of polymorphic variants retained (`m`).
    pub m: usize,
    /// Retained variant ids, in streaming order (loadings-pass allowlist).
    pub kept_variant_ids: Vec<String>,
}

/// Incremental Gram accumulator. Decouples the (pure, testable) normalization +
/// `BᵀB` accumulation from block I/O so [`build_gram`] just feeds it decoded
/// blocks in plan order. Sequential accumulation keeps float addition order
/// fixed for reproducibility.
pub struct GramBuilder {
    n_samples: usize,
    missingness_mode: MissingnessMode,
    gram: Array2<f64>,
    co_observed: Option<Array2<f64>>,
    m: usize,
    kept_variant_ids: Vec<String>,
}

impl GramBuilder {
    pub fn new(n_samples: usize, missingness_mode: MissingnessMode) -> Result<Self, PcaError> {
        if n_samples == 0 {
            return Err(PcaError::InvalidInput("sample subset is empty".to_string()));
        }
        let co_observed = match missingness_mode {
            MissingnessMode::PerPair => Some(Array2::<f64>::zeros((n_samples, n_samples))),
            MissingnessMode::MeanImpute => None,
        };
        Ok(Self {
            n_samples,
            missingness_mode,
            gram: Array2::<f64>::zeros((n_samples, n_samples)),
            co_observed,
            m: 0,
            kept_variant_ids: Vec::new(),
        })
    }

    /// Accumulate one decoded block of variants (already re-indexed into the
    /// dense `[0, n)` subset space).
    pub fn accumulate(&mut self, variants: &[ETXRoaringGenotype]) {
        let n_samples = self.n_samples;

        // Select polymorphic variants and stash their stats once.
        let mut kept = Vec::with_capacity(variants.len());
        for variant in variants {
            let stats = compute_variant_stats(variant, n_samples);
            if is_polymorphic(&stats) {
                kept.push((variant, stats));
            }
        }
        if kept.is_empty() {
            return;
        }

        // Normalized block matrix B (n_samples × kept). Allocate uninitialized
        // and let the filler write every element (hom-ref for all samples, then
        // het/hom-alt/missing overrides; missing → 0 for mean-imputation).
        let n_kept = kept.len();
        let mut b_uninit = Array2::<f64>::uninit((n_samples, n_kept));
        for (col_idx, (variant, stats)) in kept.iter().enumerate() {
            let mut column = b_uninit.column_mut(col_idx);
            fill_normalized_column_uninit(&mut column, variant, stats);
        }
        // SAFETY: every column above is fully written by the filler.
        let b = unsafe { b_uninit.assume_init() };

        // G_raw += B · Bᵀ  (accumulate in place; BLAS-parallel GEMM).
        general_mat_mul(1.0, &b, &b.t(), 1.0, &mut self.gram);

        // C += O · Oᵀ for the per-pair denominator.
        if let Some(ref mut c) = self.co_observed {
            let mut o = Array2::<f64>::zeros((n_samples, n_kept));
            for (col_idx, (variant, _)) in kept.iter().enumerate() {
                let mut column = o.column_mut(col_idx);
                fill_observed_column(&mut column, variant);
            }
            general_mat_mul(1.0, &o, &o.t(), 1.0, c);
        }

        for (variant, _) in &kept {
            self.kept_variant_ids.push(variant.variant_id.clone());
        }
        self.m += n_kept;
    }

    /// Fold in the global Hail normalization and return the assembled Gram.
    pub fn finalize(mut self) -> Result<GramOutput, PcaError> {
        if self.m == 0 {
            return Err(PcaError::NoVariantsAfterFilter);
        }
        match self.missingness_mode {
            MissingnessMode::MeanImpute => {
                let denom = self.m as f64 / 2.0;
                self.gram.mapv_inplace(|v| v / denom);
            }
            MissingnessMode::PerPair => {
                // Per-pair: divide each entry by its own co-observed count / 2.
                // Pairs that never co-occur (count 0) collapse to 0.
                let c = self
                    .co_observed
                    .as_ref()
                    .expect("co_observed present in PerPair mode");
                ndarray::Zip::from(&mut self.gram)
                    .and(c)
                    .for_each(|g, &count| {
                        if count > 0.0 {
                            *g /= count / 2.0;
                        } else {
                            *g = 0.0;
                        }
                    });
            }
        }
        Ok(GramOutput {
            gram: self.gram,
            m: self.m,
            kept_variant_ids: self.kept_variant_ids,
        })
    }
}

/// Stream `blocks` (already planned with the sample filter baked in) and build
/// the normalized Gram over the `n_samples`-sample subset.
pub fn build_gram(
    blocks: &[BlockMetadata],
    n_samples: usize,
    missingness_mode: MissingnessMode,
) -> Result<GramOutput, PcaError> {
    empiroar_core::cancel::check_cancelled()?;
    let mut builder = GramBuilder::new(n_samples, missingness_mode)?;
    let progress = empiroar_runtime::progress::ProgressReporter::new(
        "PCA Gram",
        "blocks",
        blocks.len() as u64,
        true,
        empiroar_runtime::progress::DEFAULT_PROGRESS_INTERVAL_SECS,
    );
    for block in blocks {
        empiroar_core::cancel::check_cancelled()?;
        let variants =
            ParquetGenotypeRepository::process_block_from_metadata(block).map_err(|e| {
                PcaError::Io(format!("failed to load block {}: {e}", block.block_index))
            })?;
        builder.accumulate(&variants);
        progress.add(1);
    }
    builder.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_gram_pass_does_not_become_no_variants_success_path() {
        const CHILD: &str = "EMPIROAR_PCA_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "gram::tests::cancelled_gram_pass_does_not_become_no_variants_success_path",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                empiroar_core::cancel::reset_cancel();
            }
        }
        let _reset = Reset;
        empiroar_core::cancel::request_cancel();

        let err = match build_gram(&[], 2, MissingnessMode::MeanImpute) {
            Err(err) => err,
            Ok(_) => panic!("cancelled Gram pass must fail"),
        };

        assert!(matches!(err, PcaError::Cancelled));
    }
    use crate::normalize::tests::geno;
    use approx::assert_abs_diff_eq;

    /// Independent reference: build Hail's normalized M (variants×samples) with
    /// the *literal* `(g-2p)/sqrt(2·m·p(1-p))` entry and missing→0, then form
    /// `G = MᵀM`. This validates the production sd0 + `/(m/2)` path against the
    /// definition it claims to equal.
    fn hail_reference_gram(variants: &[ETXRoaringGenotype], n: usize) -> Array2<f64> {
        // Keep only polymorphic variants; collect (mean_gt, codes).
        let mut kept: Vec<(f64, Vec<f64>)> = Vec::new();
        for v in variants {
            let stats = compute_variant_stats(v, n);
            if !is_polymorphic(&stats) {
                continue;
            }
            let mut codes = vec![0.0f64; n]; // hom-ref default; missing = NaN
            for i in v.hets.iter() {
                codes[i as usize] = 1.0;
            }
            for i in v.encoded_homs.iter() {
                codes[i as usize] = 2.0;
            }
            for i in v.missings.iter() {
                codes[i as usize] = f64::NAN;
            }
            kept.push((stats.mean_gt, codes));
        }
        let m = kept.len();
        let mut g = Array2::<f64>::zeros((n, n));
        for (mean_gt, codes) in &kept {
            let p = mean_gt / 2.0;
            let denom = (2.0 * m as f64 * p * (1.0 - p)).sqrt();
            let mut row = vec![0.0f64; n];
            for (s, &c) in codes.iter().enumerate() {
                row[s] = if c.is_nan() {
                    0.0
                } else {
                    (c - 2.0 * p) / denom
                };
            }
            for i in 0..n {
                for j in 0..n {
                    g[[i, j]] += row[i] * row[j];
                }
            }
        }
        g
    }

    #[test]
    fn gram_matches_hail_reference_definition() {
        let n = 5;
        let variants = vec![
            geno("v1", &[0, 1, 2, 1, 0]),
            geno("v2", &[2, 0, 1, 2, 1]),
            geno("v3", &[0, 0, 0, 0, 0]), // monomorphic -> dropped
            geno("v4", &[1, 2, 0, 1, 2]),
        ];
        let mut builder = GramBuilder::new(n, MissingnessMode::MeanImpute).unwrap();
        builder.accumulate(&variants);
        let out = builder.finalize().unwrap();

        assert_eq!(out.m, 3, "monomorphic variant must not count toward m");
        let expected = hail_reference_gram(&variants, n);
        for i in 0..n {
            for j in 0..n {
                assert_abs_diff_eq!(out.gram[[i, j]], expected[[i, j]], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn per_pair_differs_from_mean_impute_under_missingness() {
        let n = 4;
        // Structured missingness so some pairs co-observe fewer variants.
        let variants = vec![
            geno("v1", &[0, 1, 2, -1]),
            geno("v2", &[1, -1, 0, 2]),
            geno("v3", &[2, 0, 1, 1]),
        ];
        let mi = build_gram_from_variants(&variants, n, MissingnessMode::MeanImpute);
        let pp = build_gram_from_variants(&variants, n, MissingnessMode::PerPair);

        // The two denominators must produce a different Gram somewhere.
        let mut max_diff = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                max_diff = max_diff.max((mi.gram[[i, j]] - pp.gram[[i, j]]).abs());
            }
        }
        assert!(max_diff > 1e-9, "per-pair must differ from mean-impute");
    }

    fn build_gram_from_variants(
        variants: &[ETXRoaringGenotype],
        n: usize,
        mode: MissingnessMode,
    ) -> GramOutput {
        let mut b = GramBuilder::new(n, mode).unwrap();
        b.accumulate(variants);
        b.finalize().unwrap()
    }
}
