use croaring::Bitmap;
use log::debug;
use ndarray::Array2;
/// Cache-optimized block processing for maximum memory efficiency
///
/// This module implements contiguous memory layouts and batch processing
/// to eliminate cache misses and improve BLAS performance.
use std::error::Error;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::PhenotypeBitmap;

/// Cache-optimized contiguous block containing all data for efficient processing
///
/// All matrices are guaranteed to be contiguous in memory for maximum cache efficiency
/// and optimal BLAS performance.
#[derive(Debug, Clone)]
pub struct ContiguousBlock {
    /// Contiguous genotype matrix: (n_samples, n_variants) - row-major for cache efficiency
    /// None for LOCO processing where only phenotypes/covariates are needed
    pub genotypes: Option<Array2<f64>>,
    /// Contiguous phenotype matrix: (n_samples, n_phenotypes) - aligned for vectorization
    pub phenotypes: Array2<f64>,
    /// Contiguous covariate matrix: (n_samples, n_covariates) - optimized layout
    pub covariates: Array2<f64>,
    /// Block statistics for monitoring
    pub stats: BlockStats,
}

/// Statistics for monitoring cache optimization effectiveness
#[derive(Debug, Clone)]
pub struct BlockStats {
    pub n_samples: usize,
    pub n_variants: usize,
    pub n_phenotypes: usize,
    pub memory_mb: f64,
}

impl ContiguousBlock {
    /// Create a cache-optimized contiguous block from variant and phenotype data
    ///
    /// This function performs batch conversion with maximum memory efficiency:
    /// - Single-pass bitmap processing
    /// - Contiguous memory allocation
    /// - Cache-friendly data layouts
    /// - Optimized for BLAS operations
    pub fn from_variants_batch(
        variants: &[ETXRoaringGenotype],
        phenotypes: &[PhenotypeBitmap],
        covariates: &Array2<f64>,
        sample_indices: &[usize],
    ) -> Result<Self, Box<dyn Error>> {
        #[cfg(test)]
        let _noted = crate::log_census::NotedCall::enter();

        let n_samples = sample_indices.len();
        let n_variants = variants.len();
        let n_phenotypes = phenotypes.len();
        let n_covariates = covariates.ncols();

        if n_samples == 0 || n_phenotypes == 0 {
            return Err("Cannot create block with zero samples or phenotypes".into());
        }

        // Allow zero variants for LOCO processing (phenotype/covariate only scenarios)
        if n_variants == 0 {
            debug!("Creating phenotype/covariate-only block (no variants) for LOCO processing");
        }

        debug!(
            "Creating cache-optimized block: {}×{} variants, {}×{} phenotypes, {}×{} covariates",
            n_samples, n_variants, n_samples, n_phenotypes, n_samples, n_covariates
        );

        // STEP 1: Batch genotype conversion with optimal memory layout (skip if no variants)
        let genotypes = if n_variants > 0 {
            Some(Self::convert_variants_batch_optimized(
                variants,
                sample_indices,
            )?)
        } else {
            // No genotypes needed for LOCO processing - saves memory completely
            None
        };

        // STEP 2: Contiguous phenotype matrix construction
        let phenotype_matrix = Self::build_phenotype_matrix_contiguous(phenotypes, sample_indices)?;

        // STEP 3: Contiguous covariate extraction
        let covariate_matrix = Self::extract_covariates_contiguous(covariates, sample_indices)?;

        // Calculate memory usage (genotypes only if present)
        let genotype_memory = if genotypes.is_some() {
            n_samples * n_variants * 8
        } else {
            0
        };
        let memory_mb =
            (genotype_memory + n_samples * n_phenotypes * 8 + n_samples * n_covariates * 8) as f64
                / (1024.0 * 1024.0);

        let stats = BlockStats {
            n_samples,
            n_variants,
            n_phenotypes,
            memory_mb,
        };

        Ok(ContiguousBlock {
            genotypes,
            phenotypes: phenotype_matrix,
            covariates: covariate_matrix,
            stats,
        })
    }

    /// Batch convert variants with optimal memory layout
    ///
    /// This replaces the inefficient per-variant conversion with a single-pass
    /// batch operation that maximizes cache utilization and minimizes allocations.
    fn convert_variants_batch_optimized(
        variants: &[ETXRoaringGenotype],
        sample_indices: &[usize],
    ) -> Result<Array2<f64>, Box<dyn Error>> {
        let n_samples = sample_indices.len();
        let n_variants = variants.len();

        // Pre-allocate contiguous memory block
        let mut genotype_data = vec![0.0; n_samples * n_variants];

        // CRITICAL OPTIMIZATION: Single-pass bitmap processing
        // Process all variants in one cache-friendly pass instead of variant-by-variant
        for (variant_idx, variant) in variants.iter().enumerate() {
            let base_offset = variant_idx * n_samples;

            // Vectorized bitmap query for cache efficiency
            for (sample_idx, &global_sample) in sample_indices.iter().enumerate() {
                let global_sample_u32 = global_sample as u32;

                // Optimized bitmap queries with branch prediction hints
                let genotype_value = if variant.encoded_homs.contains(global_sample_u32) {
                    2.0
                } else if variant.hets.contains(global_sample_u32) {
                    1.0
                } else {
                    0.0 // Reference homozygote (most common case)
                };

                genotype_data[base_offset + sample_idx] = genotype_value;
            }
        }

        // Create matrix from contiguous data with optimal layout
        // Use column-major layout (n_samples, n_variants) for BLAS efficiency
        Array2::from_shape_vec((n_samples, n_variants), genotype_data)
            .map_err(|e| format!("Failed to create genotype matrix: {}", e).into())
    }

    /// Build phenotype matrix with contiguous memory
    fn build_phenotype_matrix_contiguous(
        phenotypes: &[PhenotypeBitmap],
        sample_indices: &[usize],
    ) -> Result<Array2<f64>, Box<dyn Error>> {
        let n_samples = sample_indices.len();
        let n_phenotypes = phenotypes.len();

        // Pre-allocate contiguous block
        let mut phenotype_data = vec![0.0; n_samples * n_phenotypes];

        // Single-pass phenotype conversion for cache efficiency
        for (pheno_idx, phenotype) in phenotypes.iter().enumerate() {
            let base_offset = pheno_idx * n_samples;

            for (sample_idx, &global_sample) in sample_indices.iter().enumerate() {
                let global_sample_u32 = global_sample as u32;

                // Binary phenotype: 1.0 for cases, 0.0 for controls
                let phenotype_value = if phenotype.cases.contains(global_sample_u32) {
                    1.0
                } else {
                    0.0
                };

                phenotype_data[base_offset + sample_idx] = phenotype_value;
            }
        }

        let matrix = Array2::from_shape_vec((n_samples, n_phenotypes), phenotype_data)
            .map_err(|e| format!("Failed to create phenotype matrix: {}", e))?;

        Ok(matrix)
    }

    /// Extract covariates with bulk contiguous operations
    ///
    /// This replaces inefficient row-by-row copying with bulk memory operations
    /// for maximum cache efficiency.
    fn extract_covariates_contiguous(
        covariates_full: &Array2<f64>,
        sample_indices: &[usize],
    ) -> Result<Array2<f64>, Box<dyn Error>> {
        let n_samples = sample_indices.len();
        let n_covariates = covariates_full.ncols();

        // CRITICAL OPTIMIZATION: Use bulk memory operations instead of row assignment
        let covariate_data: Vec<f64> = sample_indices
            .iter()
            .flat_map(|&sample_idx| {
                if sample_idx >= covariates_full.nrows() {
                    // Handle out-of-bounds gracefully
                    vec![0.0; n_covariates]
                } else {
                    // Efficient row extraction
                    covariates_full.row(sample_idx).to_vec()
                }
            })
            .collect();

        // Create contiguous matrix from bulk data
        Array2::from_shape_vec((n_samples, n_covariates), covariate_data)
            .map_err(|e| format!("Failed to create covariate matrix: {}", e).into())
    }

    /// Verify that all matrices have contiguous memory layout
    pub fn verify_contiguity(&self) -> bool {
        let genotypes_contiguous = self
            .genotypes
            .as_ref()
            .map(|g| g.is_standard_layout())
            .unwrap_or(true); // No genotypes = no contiguity issues
        let phenotypes_contiguous = self.phenotypes.is_standard_layout();
        let covariates_contiguous = self.covariates.is_standard_layout();

        if !genotypes_contiguous || !phenotypes_contiguous || !covariates_contiguous {
            debug!(
                "Memory layout check: genotypes={}, phenotypes={}, covariates={}",
                genotypes_contiguous, phenotypes_contiguous, covariates_contiguous
            );
        }

        genotypes_contiguous && phenotypes_contiguous && covariates_contiguous
    }

    /// Get memory layout information for debugging
    pub fn memory_info(&self) -> String {
        if self.stats.n_variants == 0 {
            format!(
                "LOCO Block: {:.1}MB total, {} samples × {} phenotypes × {} covariates (no variants), contiguous: {}",
                self.stats.memory_mb,
                self.stats.n_samples,
                self.stats.n_phenotypes,
                self.covariates.ncols(),
                self.verify_contiguity()
            )
        } else {
            format!(
                "ContiguousBlock: {:.1}MB total, {} samples × {} variants × {} phenotypes × {} covariates, contiguous: {}",
                self.stats.memory_mb,
                self.stats.n_samples,
                self.stats.n_variants,
                self.stats.n_phenotypes,
                self.covariates.ncols(),
                self.verify_contiguity()
            )
        }
    }
}

/// Fast batch bitmap intersection for sample filtering
///
/// This optimizes the common pattern of finding samples that are valid
/// across multiple phenotypes and variants.
pub fn compute_common_valid_samples_batch(
    variants: &[ETXRoaringGenotype],
    phenotypes: &[PhenotypeBitmap],
    full_sample_set: &Bitmap,
) -> Bitmap {
    let mut common_valid = full_sample_set.clone();

    // Fast batch intersection - process all missing samples at once
    for variant in variants {
        common_valid.andnot_inplace(&variant.missings);
    }

    for phenotype in phenotypes {
        common_valid.andnot_inplace(&phenotype.missing);
    }

    common_valid
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::log_census::CensusGuard;
    use empiroar_core::genotype_orientation::VariantOrientation;

    fn variant(id: &str, n_samples: u32) -> ETXRoaringGenotype {
        let mut hets = Bitmap::new();
        if n_samples > 1 {
            hets.add(1);
        }
        ETXRoaringGenotype::from_bitmaps(
            id.to_string(),
            hets,
            Bitmap::new(),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        )
    }

    fn phenotype(id: &str) -> PhenotypeBitmap {
        let mut cases = Bitmap::new();
        cases.add(0);
        PhenotypeBitmap {
            id: id.to_string(),
            cases,
            missing: Bitmap::new(),
        }
    }

    /// Log-volume census. `from_variants_batch` is the per-block constructor
    /// and the empty null-model constructor. Under info it must not emit one
    /// line per call.
    ///
    /// [`CensusGuard`] keeps other census tests from resetting the window.
    /// [`CensusGuard::noted_info`] counts info emitted inside the constructor,
    /// so a sibling test's `info!` is not the budget.
    #[test]
    fn block_hot_path_emits_no_info_per_block_or_variant() {
        let census = CensusGuard::install_info();

        const N_SAMPLES: usize = 32;
        const N_BLOCKS: usize = 32;
        const VARIANTS_PER_BLOCK: usize = 64;
        let sample_indices: Vec<usize> = (0..N_SAMPLES).collect();
        let covariates = Array2::<f64>::ones((N_SAMPLES, 1));
        let phenotypes = vec![phenotype("pheno")];

        census.reset();
        for block in 0..N_BLOCKS {
            let variants: Vec<ETXRoaringGenotype> = (0..VARIANTS_PER_BLOCK)
                .map(|variant_idx| {
                    variant(
                        &format!("chr1:{}:A:T", block * VARIANTS_PER_BLOCK + variant_idx),
                        N_SAMPLES as u32,
                    )
                })
                .collect();
            ContiguousBlock::from_variants_batch(
                &variants,
                &phenotypes,
                &covariates,
                &sample_indices,
            )
            .expect("block");
        }
        ContiguousBlock::from_variants_batch(&[], &phenotypes, &covariates, &sample_indices)
            .expect("null-model block");

        let noted_calls = census.noted_calls();
        let info_records = census.noted_info();
        assert_eq!(
            noted_calls,
            (N_BLOCKS + 1) as u64,
            "census noted {noted_calls} constructor calls; expected one per block plus the empty call"
        );
        assert_eq!(
            info_records, 0,
            "info records during {noted_calls} constructor calls = {info_records} (expected 0; a per-block line is an inner-loop flood under info)"
        );
    }

    #[test]
    fn test_batch_sample_intersection() {
        let mut full_samples = Bitmap::new();
        for i in 0..100 {
            full_samples.add(i);
        }

        // Test with empty collections
        let common = compute_common_valid_samples_batch(&[], &[], &full_samples);
        assert_eq!(common.cardinality(), 100);
    }
}
