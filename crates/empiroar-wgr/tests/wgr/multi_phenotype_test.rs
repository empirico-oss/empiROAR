//! Tests for multi-phenotype WGR functionality.
//!
//! Covers:
//! - Gram matrix sharing correctness (single vs multi-phenotype produces identical results)
//! - Multi-phenotype Level 0 block processing (shape and isolation)
//! - Mixed trait-type detection
//! - Timing metadata correctness

use approx::assert_abs_diff_eq;
use empiroar_repos::phenotype_repo::detect_phenotype_type;
use empiroar_wgr::loco_generator::{
    CompactPredictionBlock, FoldGram, Level1DiagContext, LocoGenerator, PhenotypeFoldMetadata,
    PhenotypeValidSamples, SharedCVFoldAssignment, TraitType,
};
use empiroar_wgr::preprocessing::PrecomputedProjectionMatrix;
use ndarray::{Array1, Array2};

/// Create empty missingness bitmaps (no genotype missingness) for n_variants.
fn empty_missingness(n_variants: usize) -> Vec<croaring::Bitmap> {
    (0..n_variants).map(|_| croaring::Bitmap::new()).collect()
}

/// Simple deterministic PRNG (xorshift64) to avoid external dependencies.
struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// Uniform f64 in [0, 1)
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Generate a simple synthetic genotype block (n_samples x n_variants) with values in {0, 1, 2}.
fn make_genotype_block(n_samples: usize, n_variants: usize, seed: u64) -> Array2<f64> {
    let mut rng = SimpleRng::new(seed);
    Array2::from_shape_fn((n_samples, n_variants), |_| (rng.next_f64() * 2.0).round())
}

/// Generate a quantitative phenotype with mean ~0.
fn make_qt_phenotype(n_samples: usize, seed: u64) -> Array1<f64> {
    let mut rng = SimpleRng::new(seed);
    let pheno = Array1::from_shape_fn(n_samples, |_| rng.next_f64() * 4.0 - 2.0);
    let mean = pheno.mean().unwrap_or(0.0);
    pheno - mean
}

/// Generate a binary phenotype (0.0 / 1.0) with ~30% case rate.
fn make_bt_phenotype(n_samples: usize, seed: u64) -> Array1<f64> {
    let mut rng = SimpleRng::new(seed);
    Array1::from_shape_fn(n_samples, |_| if rng.next_f64() < 0.3 { 1.0 } else { 0.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Stage files are included, not submodules, so test paths stay
    // `multi_phenotype_test::tests::<test>`. Included files share this
    // module in both directions. They live under multi_phenotype_test/
    // so Cargo does not auto-discover them as another test binary.
    include!("multi_phenotype_test/gram_and_level0.rs");
    include!("multi_phenotype_test/preprocessing.rs");
    include!("multi_phenotype_test/failed_phenotype.rs");
}

// ---------------------------------------------------------------------------
// SharedCorrected gram strategy tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod shared_corrected_tests {
    use super::*;

    // Included, not a submodule, so test paths stay
    // `multi_phenotype_test::shared_corrected_tests::<test>`.
    include!("multi_phenotype_test/shared_corrected.rs");
}
