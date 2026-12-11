//! Per-marker QC gate for GRM construction.
//!
//! Beyond the PCA polymorphic guard, GRM construction (SAIGE-style) applies a
//! minor-allele-frequency floor and a maximum missing-rate. A marker is used
//! iff it is polymorphic, `MAF >= min_maf`, and `missing_rate <= max_missing_rate`.

use crate::normalize::{is_polymorphic, VariantStats};

/// Per-marker QC thresholds.
#[derive(Debug, Clone, Copy)]
pub struct GrmQc {
    pub min_maf: f64,
    pub max_missing_rate: f64,
    pub n_samples: usize,
}

impl GrmQc {
    pub fn new(min_maf: f64, max_missing_rate: f64, n_samples: usize) -> Self {
        Self {
            min_maf,
            max_missing_rate,
            n_samples,
        }
    }
}

/// Whether a marker passes GRM QC. `p = mean_gt / 2` is the alt-allele
/// frequency over called samples; MAF is `min(p, 1-p)`.
#[inline]
pub fn passes_qc(stats: &VariantStats, qc: &GrmQc) -> bool {
    if !is_polymorphic(stats) {
        return false;
    }
    let p = stats.mean_gt / 2.0;
    let maf = p.min(1.0 - p);
    if maf < qc.min_maf {
        return false;
    }
    let missing = if qc.n_samples > 0 {
        1.0 - (stats.n_called as f64 / qc.n_samples as f64)
    } else {
        1.0
    };
    missing <= qc.max_missing_rate
}
