//! Shared parquet-ALT dosage assertions for reference-swapped fixtures.

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{
    mean_alt_coded_dosage_parquet_alt, resolve_alt_dosage_parquet_alt, DatasetGenotypeCoding,
};

/// Resolve per-sample parquet-ALT dosages under dataset coding metadata.
pub fn parquet_alt_dosages_for_variant(
    variant: &ETXRoaringGenotype,
    valid: &Bitmap,
    n_samples: u32,
    coding: DatasetGenotypeCoding,
) -> Vec<f64> {
    let mut scratch = ETXRoaringGenotype::new(String::new());
    let parquet_alt = coding
        .alt_coded_for_analysis(variant, n_samples, &mut scratch)
        .expect("valid coding");
    let mean = mean_alt_coded_dosage_parquet_alt(parquet_alt, valid);
    (0..n_samples)
        .map(|sample| resolve_alt_dosage_parquet_alt(parquet_alt, sample, mean))
        .collect()
}

pub fn assert_parquet_alt_dosages(
    got: &[f64],
    variant: &ETXRoaringGenotype,
    valid: &Bitmap,
    n_samples: u32,
    coding: DatasetGenotypeCoding,
    context: &str,
) {
    let expected = parquet_alt_dosages_for_variant(variant, valid, n_samples, coding);
    assert_eq!(got.len(), expected.len(), "{context}: length mismatch");
    for (sample, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (g - e).abs() < 1e-12,
            "{context}: sample {sample} got {g}, expected {e}"
        );
    }
}
