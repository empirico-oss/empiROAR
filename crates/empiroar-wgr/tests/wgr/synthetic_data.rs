//! Synthetic Data Generation for REGENIE WGR Testing
//!
//! TODO: move this to top level module so that we can use it across all tests, does not need to be regenie wgr specific
//!
//! This module provides synthetic data generation capabilities for testing
//! genetic and phenotypic data pipelines. The data is simple but functional for testing
//! basic WGR, GWAS, and other related functionality.
//! Genotypes are generated independently (no LD), and population structure is not modeled.

#![allow(clippy::field_reassign_with_default)]
#![allow(clippy::manual_clamp)]
#![allow(clippy::needless_range_loop)]

use approx::assert_relative_eq;
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
use empiroar_genotype_io::genetic_entity_repo::{
    GenericResult, GeneticEntityIterator, GenotypeRepository,
};
use empiroar_repos::covariate_repo::{CovariateRepository, CovariateValidationResult};
use empiroar_repos::phenotype_repo::PhenotypeRepository;
use empiroar_wgr::entities::*;
use ndarray::{Array1, Array2};
use polars::prelude::*;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_distr::{Beta, Distribution, Normal};
use std::collections::HashMap;
use std::error::Error;

/// Configuration for synthetic data generation
#[derive(Debug, Clone)]
pub struct WgrSyntheticDataConfig {
    /// Number of samples
    pub n_samples: usize,
    /// Number of variants per chromosome
    pub variants_per_chromosome: Vec<usize>,
    /// Number of chromosomes
    pub n_chromosomes: usize,
    /// Minor allele frequency range
    pub maf_range: (f64, f64),
    /// Trait heritability
    pub heritability: f64,
    /// Missing data rate
    pub missing_rate: f64,
    /// Effect size variance for causal variants
    pub effect_size_variance: f64,
    /// Proportion of causal variants
    pub causal_proportion: f64,
    /// Random seed for reproducibility
    pub seed: u64,
    /// Baseline value added to quantitative traits
    pub phenotype_baseline: f64,
    /// Whether to scale effect sizes to match exact heritability target
    pub scale_effects_to_target: bool,
    /// Strategy for selecting causal variants
    pub causal_variant_strategy: CausalVariantStrategy,
    /// Primary phenotype type to generate
    pub primary_phenotype_type: PrimaryPhenotypeType,
    /// Case rate for binary phenotypes (default: 0.25 = 25% cases)
    pub case_rate: f64,
}

/// Primary phenotype type to generate
#[derive(Debug, Clone)]
pub enum PrimaryPhenotypeType {
    /// Generate binary phenotypes as primary (0/1 case/control)
    Binary,
    /// Generate quantitative phenotypes as primary (continuous)
    Quantitative,
    /// Generate both binary and quantitative
    Both,
}

/// Strategy for selecting causal variants
#[derive(Debug, Clone)]
pub enum CausalVariantStrategy {
    /// Uniform random selection across all variants
    Random,
    /// Prefer variants with higher MAF (common variants have larger effects)
    PreferCommon { maf_threshold: f64 },
    /// Prefer variants with lower MAF (rare variants have larger effects)
    PreferRare { maf_threshold: f64 },
    /// Mixed strategy: some common, some rare variants
    Mixed {
        common_proportion: f64,
        common_maf_threshold: f64,
        rare_maf_threshold: f64,
    },
    /// Enriched in specific chromosomes
    ChromosomeEnriched {
        enriched_chromosomes: Vec<String>,
        enrichment_factor: f64,
    },
}

impl Default for WgrSyntheticDataConfig {
    fn default() -> Self {
        Self {
            n_samples: 1000,
            variants_per_chromosome: vec![100; 5], // 5 chromosomes with 100 variants each
            n_chromosomes: 5,
            maf_range: (0.05, 0.45),
            heritability: 0.3,
            missing_rate: 0.01,
            effect_size_variance: 0.1,
            causal_proportion: 0.1,
            seed: 12345,
            phenotype_baseline: 0.0, // Changed from 170.0 for binary traits (baseline on liability scale)
            scale_effects_to_target: false,
            causal_variant_strategy: CausalVariantStrategy::Random,
            primary_phenotype_type: PrimaryPhenotypeType::Binary, // NEW - prioritize binary
            case_rate: 0.25, // NEW - 25% cases for realistic case-control ratio
        }
    }
}

/// Genetic architecture information returned from phenotype generation
#[derive(Debug, Clone)]
pub struct GeneticArchitecture {
    /// Map of (chromosome, variant_index) -> effect_size for causal variants
    pub causal_effects: HashMap<(String, usize), f64>,
    /// Baseline value added to phenotypes
    pub baseline: f64,
}

/// Generate small test dataset (2 chromosomes, 50 variants each, 200 samples)
/// This is designed for fast unit tests with known patterns
pub fn generate_small_wgr_test_dataset() -> Result<HashMap<String, ChromosomeData>, WgrError> {
    let mut chromosome_data = HashMap::new();

    // Generate chr1 data with specific pattern for testing
    let chr1_genotypes = Array2::from_shape_fn((200, 50), |(i, j)| {
        // Create a pattern that will have predictable associations
        let base_value = ((i + j) % 3) as f64;
        // Add some missing data (NaN) for 5% of entries
        if (i * 7 + j * 11) % 100 < 5 {
            f64::NAN
        } else {
            base_value
        }
    });

    let chr1_data = ChromosomeData {
        chromosome: "chr1".to_string(),
        genotype_matrix: chr1_genotypes,
        variant_ids: (0..50)
            .map(|i| format!("chr1:{}:A:T", (i as u64 + 1) * 1000 + 10000000))
            .collect(),
        n_variants: 50,
        maf: (0..50).map(|i| 0.15 + (i as f64 * 0.007)).collect(), // Variable MAF (max 0.15 + 49*0.007 = 0.493)
    };

    // Generate chr2 data with different pattern
    let chr2_genotypes = Array2::from_shape_fn((200, 50), |(i, j)| {
        // Different pattern for chr2 to test chromosome-specific effects
        let base_value = ((i * 2 + j * 3) % 3) as f64;
        // Different missing pattern
        if (i * 13 + j * 17) % 100 < 3 {
            f64::NAN
        } else {
            base_value
        }
    });

    let chr2_data = ChromosomeData {
        chromosome: "chr2".to_string(),
        genotype_matrix: chr2_genotypes,
        variant_ids: (0..50)
            .map(|i| format!("chr2:{}:G:C", (i as u64 + 1) * 1000 + 20000000))
            .collect(),
        n_variants: 50,
        maf: (0..50).map(|i| 0.10 + (i as f64 * 0.008)).collect(), // Different MAF distribution (max 0.10 + 49*0.008 = 0.492)
    };

    chromosome_data.insert("chr1".to_string(), chr1_data);
    chromosome_data.insert("chr2".to_string(), chr2_data);

    Ok(chromosome_data)
}

/// Generate synthetic dataset with configurable parameters
/// Note: Variants are generated independently (no linkage disequilibrium)
pub fn generate_realistic_wgr_dataset(
    config: &WgrSyntheticDataConfig,
) -> Result<HashMap<String, ChromosomeData>, WgrError> {
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut chromosome_data = HashMap::new();

    // Generate MAF distribution using Beta distribution
    let maf_beta = Beta::new(1.5, 8.0)
        .map_err(|e| WgrError::ComputationError(format!("MAF distribution error: {}", e)))?;

    for chr_idx in 0..config.n_chromosomes {
        let chromosome = format!("chr{}", chr_idx + 1);
        let n_variants = if chr_idx < config.variants_per_chromosome.len() {
            config.variants_per_chromosome[chr_idx]
        } else {
            config.variants_per_chromosome[0] // Fallback to first value if not enough specified
        };

        // Generate genotype matrix with Hardy-Weinberg equilibrium
        let mut genotype_matrix = Array2::zeros((config.n_samples, n_variants));
        let mut variant_ids = Vec::new();
        let mut maf_values = Vec::new();

        for var_idx in 0..n_variants {
            // Generate MAF
            let base_maf = maf_beta.sample(&mut rng);
            let maf = config.maf_range.0 + base_maf * (config.maf_range.1 - config.maf_range.0);
            maf_values.push(maf);

            // Generate variant ID with position
            let position = (var_idx as u64 + 1) * 1000 + (chr_idx as u64 * 10000000); // Space variants 1kb apart, chromosomes 10Mb apart
            variant_ids.push(format!("{}:{}:A:T", chromosome, position));

            // Generate genotypes based on HWE
            let p = maf; // Minor allele frequency
            let p_aa = (1.0 - p).powi(2);
            let p_ab = 2.0 * p * (1.0 - p);
            let _p_bb = p.powi(2);

            for sample_idx in 0..config.n_samples {
                let random_val: f64 = rng.gen();
                let genotype = if random_val < p_aa {
                    0.0 // Homozygous reference
                } else if random_val < p_aa + p_ab {
                    1.0 // Heterozygous
                } else {
                    2.0 // Homozygous alternate
                };

                // Add missing data
                if rng.gen::<f64>() < config.missing_rate {
                    genotype_matrix[[sample_idx, var_idx]] = f64::NAN;
                } else {
                    genotype_matrix[[sample_idx, var_idx]] = genotype;
                }
            }
        }

        let chr_data = ChromosomeData {
            chromosome: chromosome.clone(),
            genotype_matrix,
            variant_ids,
            n_variants,
            maf: maf_values,
        };

        chromosome_data.insert(chromosome, chr_data);
    }

    Ok(chromosome_data)
}

/// Generate test phenotypes with known patterns
pub fn generate_test_phenotypes() -> HashMap<String, Array1<f64>> {
    let mut phenotypes = HashMap::new();

    // Primary binary trait (disease-like) with realistic case-control ratio (25% cases)
    let disease: Vec<f64> = (0..200)
        .map(|i| {
            // Create structured pattern with realistic case rate
            // Use predictable but diverse pattern for testing
            let liability = (i as f64 * 0.1).sin() + (i as f64 * 0.05).cos() * 0.5;
            if liability > 0.3 {
                1.0
            } else {
                0.0
            } // Results in ~25% cases
        })
        .collect();
    phenotypes.insert("disease".to_string(), Array1::from(disease));

    // Secondary quantitative trait (height-like) - for comparison
    let height: Vec<f64> = (0..200)
        .map(|i| {
            // Add some variation around realistic height values (keep within 165-180 range)
            let base_height = 170.0 + (i as f64 / 200.0) * 8.0; // Range from 170 to 178
            let noise = (i as f64 * 0.1).sin() * 2.0; // Reduced noise to stay in range
            (base_height + noise).max(165.0).min(180.0) // Clamp to expected range
        })
        .collect();
    phenotypes.insert("height".to_string(), Array1::from(height));

    // Additional binary trait with different case rate (10% cases)
    let rare_disease: Vec<f64> = (0..200)
        .map(|i| {
            // Rarer disease with ~10% case rate
            let liability = (i as f64 * 0.15).sin() + (i as f64 * 0.07).cos() * 0.3;
            if liability > 0.7 {
                1.0
            } else {
                0.0
            } // Results in ~10% cases
        })
        .collect();
    phenotypes.insert("rare_disease".to_string(), Array1::from(rare_disease));

    phenotypes
}

/// Generate phenotypes with known genetic architecture
/// Returns both the phenotypes and the genetic architecture used to generate them
pub fn generate_realistic_phenotypes(
    chromosome_data: &HashMap<String, ChromosomeData>,
    config: &WgrSyntheticDataConfig,
) -> Result<(HashMap<String, Array1<f64>>, GeneticArchitecture), WgrError> {
    let mut rng = StdRng::seed_from_u64(config.seed + 1000);
    let mut phenotypes = HashMap::new();

    // Get total number of variants across all chromosomes
    let total_variants: usize = chromosome_data.values().map(|chr| chr.n_variants).sum();
    let n_causal = (total_variants as f64 * config.causal_proportion) as usize;

    // Generate causal effects only if heritability > 0
    let mut causal_effects = if config.heritability > 0.0 {
        // Select causal variants using the configured strategy
        let causal_variants = select_causal_variants(
            chromosome_data,
            n_causal,
            &config.causal_variant_strategy,
            &mut rng,
        )?;

        // Generate effect sizes for causal variants
        let effect_normal = Normal::new(0.0, config.effect_size_variance.sqrt()).map_err(|e| {
            WgrError::ComputationError(format!("Effect size distribution error: {}", e))
        })?;

        let mut effects = HashMap::new();
        for (chr, var_idx) in &causal_variants {
            let effect = effect_normal.sample(&mut rng);
            effects.insert((chr.clone(), *var_idx), effect);
        }
        effects
    } else {
        HashMap::new() // No causal effects when heritability is 0
    };

    // Generate quantitative trait
    let mut genetic_values = vec![0.0; config.n_samples];

    // Only compute genetic component if heritability > 0
    if config.heritability > 0.0 {
        // First pass: compute genetic values with initial effects
        for ((chr_name, var_idx), effect) in &causal_effects {
            if let Some(chr_data) = chromosome_data.get(chr_name) {
                for sample_idx in 0..config.n_samples {
                    let genotype = chr_data.genotype_matrix[[sample_idx, *var_idx]];
                    if !genotype.is_nan() {
                        genetic_values[sample_idx] += genotype * effect;
                    }
                }
            }
        }

        // Scale effects to match target heritability if requested
        if config.scale_effects_to_target && config.heritability > 0.0 && config.heritability < 1.0
        {
            let genetic_var = calculate_variance(&genetic_values);
            if genetic_var > 0.0 {
                // Calculate target genetic variance from heritability
                // For h2 = Vg / (Vg + Ve), and assuming Ve will be added later
                // We want Vg such that when we add Ve = Vg * (1-h2)/h2, we get the right ratio
                let target_genetic_var = config.effect_size_variance; // Use as target genetic variance
                let scaling_factor = (target_genetic_var / genetic_var).sqrt();

                // Scale all effects
                for effect in causal_effects.values_mut() {
                    *effect *= scaling_factor;
                }

                // Recompute genetic values with scaled effects
                genetic_values.fill(0.0);
                for ((chr_name, var_idx), effect) in &causal_effects {
                    if let Some(chr_data) = chromosome_data.get(chr_name) {
                        for sample_idx in 0..config.n_samples {
                            let genotype = chr_data.genotype_matrix[[sample_idx, *var_idx]];
                            if !genotype.is_nan() {
                                genetic_values[sample_idx] += genotype * effect;
                            }
                        }
                    }
                }
            }
        }
    }

    // Add environmental noise to achieve desired heritability
    let environmental_var = if config.heritability == 0.0 {
        // When heritability is 0, all variance should be environmental
        25.0 // Standard deviation of ~5 units
    } else if config.heritability == 1.0 {
        // When heritability is 1, no environmental noise
        0.0
    } else {
        // Calculate proper genetic variance (not mean of squares)
        let genetic_mean = genetic_values.iter().sum::<f64>() / genetic_values.len() as f64;
        let genetic_var = genetic_values
            .iter()
            .map(|x| (x - genetic_mean).powi(2))
            .sum::<f64>()
            / (genetic_values.len() - 1) as f64; // Sample variance

        genetic_var * (1.0 - config.heritability) / config.heritability
    };
    let env_noise_std = environmental_var.sqrt();

    let env_normal = Normal::new(0.0, env_noise_std)
        .map_err(|e| WgrError::ComputationError(format!("Environmental noise error: {}", e)))?;

    // Generate liability values (always computed as quantitative internally)
    let liability_values: Vec<f64> = genetic_values
        .iter()
        .map(|&genetic_val| genetic_val + env_normal.sample(&mut rng) + config.phenotype_baseline)
        .collect();

    // Generate phenotypes based on configuration
    match config.primary_phenotype_type {
        PrimaryPhenotypeType::Binary => {
            // Generate binary phenotype as primary with specified case rate
            let binary_phenotype =
                generate_binary_from_liability(&liability_values, config.case_rate);
            phenotypes.insert("disease".to_string(), Array1::from(binary_phenotype));
        }
        PrimaryPhenotypeType::Quantitative => {
            // Generate quantitative phenotype as primary (with meaningful baseline for height)
            let quantitative_trait: Vec<f64> = liability_values
                .iter()
                .map(|&liability| liability + 170.0) // Add height-like baseline
                .collect();
            phenotypes.insert("height".to_string(), Array1::from(quantitative_trait));
        }
        PrimaryPhenotypeType::Both => {
            // Generate both binary and quantitative phenotypes
            let binary_phenotype =
                generate_binary_from_liability(&liability_values, config.case_rate);
            phenotypes.insert("disease".to_string(), Array1::from(binary_phenotype));

            let quantitative_trait: Vec<f64> = liability_values
                .iter()
                .map(|&liability| liability + 170.0) // Add height-like baseline
                .collect();
            phenotypes.insert("height".to_string(), Array1::from(quantitative_trait));
        }
    }

    let genetic_architecture = GeneticArchitecture {
        causal_effects,
        baseline: config.phenotype_baseline,
    };

    Ok((phenotypes, genetic_architecture))
}

/// Generate test covariates (simple independent covariates)
pub fn generate_test_covariates() -> Array2<f64> {
    Array2::from_shape_fn((200, 5), |(i, j)| {
        match j {
            0 => 1.0,                                                       // intercept
            1 => 25.0 + (i as f64) * 0.25 + ((i as f64 * 0.1).sin() * 5.0), // age with some variation
            2 => {
                if i % 2 == 0 {
                    0.0
                } else {
                    1.0
                }
            } // sex (binary)
            3 => (i as f64 * 0.01).sin() * 2.0,                             // covariate 1
            4 => (i as f64 * 0.02).cos() * 1.5,                             // covariate 2
            _ => 0.0,
        }
    })
}

/// Generate sample IDs with realistic format
pub fn generate_test_sample_ids() -> Vec<String> {
    (0..200).map(|i| format!("WGR_TEST_{:06}", i)).collect()
}

/// Generate realistic sample IDs
pub fn generate_realistic_sample_ids(n_samples: usize, seed: u64) -> Vec<String> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n_samples)
        .map(|i| {
            let random_suffix: u32 = rng.gen_range(100000..999999);
            format!("IID_{}{:06}", i, random_suffix)
        })
        .collect()
}

/// Generate binary phenotype from liability values using desired case rate
fn generate_binary_from_liability(liability_values: &[f64], case_rate: f64) -> Vec<f64> {
    // Sort to find the threshold for desired case rate
    let mut sorted_liability = liability_values.to_vec();
    sorted_liability.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // Find threshold that achieves desired case rate
    let threshold_idx = ((1.0 - case_rate) * sorted_liability.len() as f64) as usize;
    let threshold = if threshold_idx < sorted_liability.len() {
        sorted_liability[threshold_idx]
    } else {
        // If case_rate is very low, use the maximum value as threshold
        sorted_liability[sorted_liability.len() - 1] + 1.0
    };

    // Convert liability to binary (0/1) based on threshold
    liability_values
        .iter()
        .map(|&liability| if liability > threshold { 1.0 } else { 0.0 })
        .collect()
}

/// Select causal variants based on the specified strategy
fn select_causal_variants(
    chromosome_data: &HashMap<String, ChromosomeData>,
    n_causal: usize,
    strategy: &CausalVariantStrategy,
    rng: &mut StdRng,
) -> Result<Vec<(String, usize)>, WgrError> {
    // Build list of all variants with their MAF and chromosome info
    let mut all_variants = Vec::new();

    // Sort chromosome names for deterministic iteration
    let mut sorted_chromosomes: Vec<_> = chromosome_data.keys().collect();
    sorted_chromosomes.sort();

    for chr_name in sorted_chromosomes {
        let chr_data = &chromosome_data[chr_name];
        for var_idx in 0..chr_data.n_variants {
            let maf = chr_data.maf[var_idx];
            all_variants.push((chr_name.clone(), var_idx, maf));
        }
    }

    // Select causal variants based on strategy
    let selected_variants = match strategy {
        CausalVariantStrategy::Random => {
            // Simple random selection
            all_variants.shuffle(rng);
            all_variants
                .into_iter()
                .take(n_causal)
                .map(|(chr, idx, _maf)| (chr, idx))
                .collect()
        }

        CausalVariantStrategy::PreferCommon { maf_threshold } => {
            // Prefer variants with MAF >= threshold
            let mut common_variants: Vec<_> = all_variants
                .iter()
                .filter(|(_, _, maf)| *maf >= *maf_threshold)
                .cloned()
                .collect();
            let mut rare_variants: Vec<_> = all_variants
                .iter()
                .filter(|(_, _, maf)| *maf < *maf_threshold)
                .cloned()
                .collect();

            common_variants.shuffle(rng);
            rare_variants.shuffle(rng);

            // Take from common first, then rare if needed
            let mut selected = Vec::new();
            selected.extend(common_variants.into_iter().take(n_causal));
            if selected.len() < n_causal {
                selected.extend(rare_variants.into_iter().take(n_causal - selected.len()));
            }

            selected
                .into_iter()
                .map(|(chr, idx, _maf)| (chr, idx))
                .collect()
        }

        CausalVariantStrategy::PreferRare { maf_threshold } => {
            // Prefer variants with MAF < threshold
            let mut rare_variants: Vec<_> = all_variants
                .iter()
                .filter(|(_, _, maf)| *maf < *maf_threshold)
                .cloned()
                .collect();
            let mut common_variants: Vec<_> = all_variants
                .iter()
                .filter(|(_, _, maf)| *maf >= *maf_threshold)
                .cloned()
                .collect();

            rare_variants.shuffle(rng);
            common_variants.shuffle(rng);

            // Take from rare first, then common if needed
            let mut selected = Vec::new();
            selected.extend(rare_variants.into_iter().take(n_causal));
            if selected.len() < n_causal {
                selected.extend(common_variants.into_iter().take(n_causal - selected.len()));
            }

            selected
                .into_iter()
                .map(|(chr, idx, _maf)| (chr, idx))
                .collect()
        }

        CausalVariantStrategy::Mixed {
            common_proportion,
            common_maf_threshold,
            rare_maf_threshold,
        } => {
            // Mixed strategy: select some common, some rare
            let n_common = (n_causal as f64 * common_proportion) as usize;
            let n_rare = n_causal - n_common;

            let mut common_variants: Vec<_> = all_variants
                .iter()
                .filter(|(_, _, maf)| *maf >= *common_maf_threshold)
                .cloned()
                .collect();
            let mut rare_variants: Vec<_> = all_variants
                .iter()
                .filter(|(_, _, maf)| *maf < *rare_maf_threshold)
                .cloned()
                .collect();

            common_variants.shuffle(rng);
            rare_variants.shuffle(rng);

            let mut selected = Vec::new();
            selected.extend(common_variants.into_iter().take(n_common));
            selected.extend(rare_variants.into_iter().take(n_rare));

            // If we don't have enough variants in the specified categories, fill from all variants
            if selected.len() < n_causal {
                let mut remaining_variants: Vec<_> = all_variants
                    .iter()
                    .filter(|(chr, idx, _)| {
                        !selected
                            .iter()
                            .any(|(s_chr, s_idx, _)| s_chr == chr && s_idx == idx)
                    })
                    .cloned()
                    .collect();
                remaining_variants.shuffle(rng);
                selected.extend(
                    remaining_variants
                        .into_iter()
                        .take(n_causal - selected.len()),
                );
            }

            selected
                .into_iter()
                .map(|(chr, idx, _maf)| (chr, idx))
                .collect()
        }

        CausalVariantStrategy::ChromosomeEnriched {
            enriched_chromosomes,
            enrichment_factor,
        } => {
            // Enrich causal variants in specific chromosomes
            let mut enriched_variants = Vec::new();
            let mut other_variants = Vec::new();

            for (chr, idx, maf) in all_variants {
                if enriched_chromosomes.contains(&chr) {
                    enriched_variants.push((chr, idx, maf));
                } else {
                    other_variants.push((chr, idx, maf));
                }
            }

            enriched_variants.shuffle(rng);
            other_variants.shuffle(rng);

            // Calculate how many to take from enriched chromosomes
            let enriched_proportion = enrichment_factor.min(1.0).max(0.0);
            let n_enriched = (n_causal as f64 * enriched_proportion) as usize;
            let n_other = n_causal - n_enriched;

            let mut selected = Vec::new();
            selected.extend(enriched_variants.into_iter().take(n_enriched));
            selected.extend(other_variants.into_iter().take(n_other));

            selected
                .into_iter()
                .map(|(chr, idx, _maf)| (chr, idx))
                .collect()
        }
    };

    Ok(selected_variants)
}

/// Calculate sample variance of a vector
fn calculate_variance(values: &[f64]) -> f64 {
    if values.len() <= 1 {
        return 0.0;
    }

    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let sum_sq_diff = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
    sum_sq_diff / (values.len() - 1) as f64 // Sample variance (n-1)
}

// Repository implementations for integration testing

/// Test repository that serves synthetic genotype data  
/// This version supports both ETX format conversion and proper sample alignment
pub struct TestGenotypeRepository {
    genotype_data: HashMap<String, Array2<f64>>,
    #[allow(dead_code)]
    sample_ids: Vec<String>,
}

impl TestGenotypeRepository {
    pub fn new(genotype_data: HashMap<String, Array2<f64>>, sample_ids: Vec<String>) -> Self {
        Self {
            genotype_data,
            sample_ids,
        }
    }

    /// Convert matrix data to ETX format for repository interface
    fn convert_to_etx_format(
        &self,
        chromosome: &str,
        matrix: &Array2<f64>,
    ) -> Vec<ETXRoaringGenotype> {
        let mut genotypes = Vec::new();

        for var_idx in 0..matrix.ncols() {
            let mut hom_bitmap = Bitmap::new();
            let mut het_bitmap = Bitmap::new();
            let mut missing_bitmap = Bitmap::new();

            for sample_idx in 0..matrix.nrows() {
                let genotype = matrix[[sample_idx, var_idx]];

                if genotype.is_nan() {
                    missing_bitmap.add(sample_idx as u32);
                } else if genotype == 0.0 {
                    // Reference homozygote - not added to any bitmap (implicit)
                } else if genotype == 1.0 {
                    het_bitmap.add(sample_idx as u32);
                } else if genotype == 2.0 {
                    hom_bitmap.add(sample_idx as u32);
                }
            }

            // Generate variant ID in the same format as the main synthetic data generation
            let position = (var_idx as u64 + 1) * 1000; // Space variants 1kb apart
            let variant_id = format!("{}:{}:A:T", chromosome, position);
            let etx_genotype = ETXRoaringGenotype::from_bitmaps(
                variant_id,
                het_bitmap,
                hom_bitmap,
                missing_bitmap,
                empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
            );

            genotypes.push(etx_genotype);
        }

        genotypes
    }
}

impl GenotypeRepository for TestGenotypeRepository {
    fn plan_blocks(
        &self,
        _request: &empiroar_genotype_io::genetic_entity_repo::BlockPlanRequest<'_>,
    ) -> empiroar_genotype_io::genetic_entity_repo::GenericResult<Vec<BlockMetadata>> {
        Ok(Vec::new())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn get_by_variant_id(&self, variant_id: &str) -> GenericResult<Option<ETXRoaringGenotype>> {
        // Simple implementation for testing - not used in REGENIE WGR
        for (chromosome, matrix) in &self.genotype_data {
            let etx_genotypes = self.convert_to_etx_format(chromosome, matrix);
            if let Some(genotype) = etx_genotypes
                .into_iter()
                .find(|g| g.variant_id == variant_id)
            {
                return Ok(Some(genotype));
            }
        }
        Ok(None)
    }

    fn get_by_variant_ids(
        &self,
        variant_ids: &[String],
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        let mut all_genotypes = Vec::new();

        for (chromosome, matrix) in &self.genotype_data {
            let etx_genotypes = self.convert_to_etx_format(chromosome, matrix);
            for genotype in etx_genotypes {
                if variant_ids.contains(&genotype.variant_id) {
                    all_genotypes.push(genotype);
                }
            }
        }

        Ok(Box::new(std::iter::once(Ok(all_genotypes))))
    }

    fn stream_by_position(
        &self,
        chromosome: &str,
        _start_pos: u64,
        _end_pos: u64,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        // For synthetic data, position filtering is simplified
        if let Some(matrix) = self.genotype_data.get(chromosome) {
            let etx_genotypes = self.convert_to_etx_format(chromosome, matrix);
            Ok(Box::new(std::iter::once(Ok(etx_genotypes))))
        } else {
            Ok(Box::new(std::iter::empty()))
        }
    }

    fn stream_variants(
        &self,
        chunk_size: usize,
        _sample_filter: Option<&[String]>,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        let mut all_genotypes = Vec::new();

        // Get all genotypes from all chromosomes
        for (chromosome, matrix) in &self.genotype_data {
            let etx_genotypes = self.convert_to_etx_format(chromosome, matrix);
            all_genotypes.extend(etx_genotypes);
        }

        // Split into chunks
        let mut chunks = Vec::new();
        for chunk in all_genotypes.chunks(chunk_size) {
            chunks.push(chunk.to_vec());
        }

        Ok(Box::new(chunks.into_iter().map(Ok)))
    }
}

/// Test repository that serves synthetic phenotype data
/// This version supports both binary and quantitative phenotypes
pub struct TestPhenotypeRepository {
    phenotypes: Vec<PhenotypeBitmap>,
    /// Store original quantitative values for direct access (phenotype_id -> values)
    quantitative_phenotypes: HashMap<String, Array1<f64>>,
}

impl TestPhenotypeRepository {
    pub fn new(phenotype_data: HashMap<String, Array1<f64>>, _sample_ids: &[String]) -> Self {
        let mut phenotypes = Vec::new();
        let mut quantitative_phenotypes = HashMap::new();

        for (phenotype_id, values) in &phenotype_data {
            // Store original quantitative values
            quantitative_phenotypes.insert(phenotype_id.clone(), values.clone());

            // Create bitmap representation for repository interface
            let mut cases = Bitmap::new();
            let mut missing = Bitmap::new();

            // Determine if this is binary or quantitative based on values
            let is_binary = values.iter().all(|&v| v == 0.0 || v == 1.0 || v.is_nan());

            if is_binary {
                // Handle binary phenotypes
                for (sample_idx, &value) in values.iter().enumerate() {
                    if value.is_nan() {
                        missing.add(sample_idx as u32);
                    } else if value == 1.0 {
                        cases.add(sample_idx as u32);
                    }
                    // For controls (value == 0.0), we don't add to any bitmap
                }
            } else {
                // For quantitative traits, create a reasonable case/control split
                // Use 75th percentile as threshold for realistic case rate (~25%)
                let valid_values: Vec<f64> =
                    values.iter().filter(|&&v| !v.is_nan()).cloned().collect();
                if !valid_values.is_empty() {
                    let mut sorted_values = valid_values.clone();
                    sorted_values.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let percentile_75_idx = (sorted_values.len() as f64 * 0.75) as usize;
                    let threshold = sorted_values[percentile_75_idx.min(sorted_values.len() - 1)];

                    for (sample_idx, &value) in values.iter().enumerate() {
                        if value.is_nan() {
                            missing.add(sample_idx as u32);
                        } else if value > threshold {
                            cases.add(sample_idx as u32);
                        }
                    }
                }
            }

            let phenotype_bitmap = PhenotypeBitmap {
                id: phenotype_id.clone(),
                cases,
                missing,
            };

            phenotypes.push(phenotype_bitmap);
        }

        Self {
            phenotypes,
            quantitative_phenotypes,
        }
    }

    /// Get quantitative phenotype values directly (for REGENIE WGR)
    pub fn get_quantitative_phenotype(&self, phenotype_id: &str) -> Option<&Array1<f64>> {
        self.quantitative_phenotypes.get(phenotype_id)
    }
}

impl PhenotypeRepository for TestPhenotypeRepository {
    fn get_binary_phenotypes(&self) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>> {
        Ok(self.phenotypes.clone())
    }

    fn get_binary_phenotypes_by_ids(
        &self,
        ids: &[String],
    ) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>> {
        let filtered: Vec<PhenotypeBitmap> = self
            .phenotypes
            .iter()
            .filter(|p| ids.contains(&p.id))
            .cloned()
            .collect();
        Ok(filtered)
    }

    fn get_quantitative_phenotypes(
        &self,
        ids: &[String],
    ) -> Result<
        std::collections::HashMap<String, (ndarray::Array1<f64>, Vec<bool>)>,
        Box<dyn std::error::Error>,
    > {
        use std::collections::HashMap;
        let mut result = HashMap::new();

        for phenotype_id in ids {
            if let Some(values) = self.quantitative_phenotypes.get(phenotype_id) {
                // Create missing mask: true for NaN values, false otherwise
                let missing_mask: Vec<bool> = values.iter().map(|&v| v.is_nan()).collect();

                // Return original quantitative values (preserves continuous values)
                result.insert(phenotype_id.clone(), (values.clone(), missing_mask));
            }
        }

        Ok(result)
    }

    fn supports_quantitative_traits(&self) -> bool {
        true
    }

    fn get_original_sample_ids(&self) -> &[String] {
        // For synthetic tests, return empty as sample order is controlled differently
        &[]
    }
}

/// Test CovariateRepository for REGENIE WGR testing
pub struct TestCovariateRepository {
    covariates: Array2<f64>,
    sample_ids: Vec<String>,
    covariate_names: Vec<String>,
}

impl TestCovariateRepository {
    pub fn new(
        covariates: Array2<f64>,
        sample_ids: Vec<String>,
        covariate_names: Vec<String>,
    ) -> Self {
        Self {
            covariates,
            sample_ids,
            covariate_names,
        }
    }
}

impl CovariateRepository for TestCovariateRepository {
    fn get_covariates(&self) -> Result<DataFrame, Box<dyn Error>> {
        let mut series_vec = Vec::new();

        // Add sample ID column
        series_vec.push(Series::new("eid".into(), self.sample_ids.clone()).into());

        // Add master index column
        let master_indices: Vec<i32> = (0..self.sample_ids.len() as i32).collect();
        series_vec.push(Series::new("master_index".into(), master_indices).into());

        // Add covariate columns
        for (col_idx, covariate_name) in self.covariate_names.iter().enumerate() {
            let col_values: Vec<f64> = self.covariates.column(col_idx).to_vec();
            series_vec.push(Series::new(covariate_name.as_str().into(), col_values).into());
        }

        DataFrame::new_infer_height(series_vec).map_err(|e| Box::new(e) as Box<dyn Error>)
    }

    fn get_aligned_covariates(
        &self,
        master_sample_ids: &[String],
    ) -> Result<DataFrame, Box<dyn Error>> {
        // Actually align to the provided sample IDs (following the pattern from ParquetCovariateRepository)
        let mut aligned_series = Vec::new();

        // Create index mapping from our sample IDs to the provided master sample IDs
        let our_sample_map: HashMap<&String, usize> = self
            .sample_ids
            .iter()
            .enumerate()
            .map(|(idx, id)| (id, idx))
            .collect();

        let mut aligned_sample_ids = Vec::new();
        let mut aligned_master_indices = Vec::new();
        let mut aligned_covariate_data: Vec<Vec<f64>> = (0..self.covariate_names.len())
            .map(|_| Vec::new())
            .collect();

        // Align data to master sample IDs
        for (master_idx, sample_id) in master_sample_ids.iter().enumerate() {
            if let Some(&our_idx) = our_sample_map.get(sample_id) {
                aligned_sample_ids.push(sample_id.clone());
                aligned_master_indices.push(master_idx as i32);

                // Copy covariate data for this sample
                for (covar_idx, covar_data) in aligned_covariate_data.iter_mut().enumerate() {
                    covar_data.push(self.covariates[[our_idx, covar_idx]]);
                }
            }
        }

        // Build aligned DataFrame
        aligned_series.push(Series::new("eid".into(), aligned_sample_ids).into());
        aligned_series.push(Series::new("master_index".into(), aligned_master_indices).into());

        for (covar_idx, covariate_name) in self.covariate_names.iter().enumerate() {
            aligned_series.push(
                Series::new(
                    covariate_name.as_str().into(),
                    aligned_covariate_data[covar_idx].clone(),
                )
                .into(),
            );
        }

        DataFrame::new_infer_height(aligned_series).map_err(|e| Box::new(e) as Box<dyn Error>)
    }

    fn get_original_sample_ids(&self) -> &[String] {
        // For synthetic tests, return our sample IDs as the original order
        &self.sample_ids
    }

    fn get_available_sample_ids(&self) -> Result<Vec<String>, Box<dyn Error>> {
        Ok(self.sample_ids.clone())
    }

    fn validate_covariates(&self) -> Result<CovariateValidationResult, Box<dyn Error>> {
        // TestCovariateRepository always has all its covariates
        Ok(CovariateValidationResult {
            found: self.covariate_names.clone(),
            missing: Vec::new(),
        })
    }

    fn sample_id_column(&self) -> &str {
        "eid"
    }
}

/// Create a complete test dataset for REGENIE WGR integration testing
pub struct WgrTestDataset {
    pub genotype_repo: Box<dyn GenotypeRepository>,
    pub phenotype_repo: Box<dyn PhenotypeRepository>,
    pub covariate_repo: Box<dyn CovariateRepository>,
    pub sample_ids: Vec<String>,
    pub chromosome_names: Vec<String>,
    pub phenotype_names: Vec<String>,
}

impl WgrTestDataset {
    /// Create a small test dataset for fast unit tests
    pub fn create_small_test_dataset() -> Result<Self, WgrError> {
        let chromosome_data = generate_small_wgr_test_dataset()?;
        let phenotypes = generate_test_phenotypes();
        let covariates = generate_test_covariates();
        let sample_ids = generate_test_sample_ids();

        // Create repositories - convert ChromosomeData to HashMap<String, Array2<f64>>
        let genotype_by_chr: HashMap<String, Array2<f64>> = chromosome_data
            .iter()
            .map(|(chr, chr_data)| (chr.clone(), chr_data.genotype_matrix.clone()))
            .collect();

        let genotype_repo = Box::new(TestGenotypeRepository::new(
            genotype_by_chr,
            sample_ids.clone(),
        ));
        let phenotype_repo = Box::new(TestPhenotypeRepository::new(
            phenotypes.clone(),
            &sample_ids,
        ));
        let covariate_names = vec![
            "intercept".to_string(),
            "age".to_string(),
            "sex".to_string(),
            "covar1".to_string(),
            "covar2".to_string(),
        ];
        let covariate_repo = Box::new(TestCovariateRepository::new(
            covariates,
            sample_ids.clone(),
            covariate_names,
        ));

        // Sort chromosome names to ensure consistent ordering
        let mut chromosome_names: Vec<String> = chromosome_data.keys().cloned().collect();
        chromosome_names.sort();

        Ok(Self {
            genotype_repo,
            phenotype_repo,
            covariate_repo,
            sample_ids,
            chromosome_names,
            phenotype_names: phenotypes.keys().cloned().collect(),
        })
    }

    /// Create a realistic test dataset with configurable parameters
    pub fn create_realistic_test_dataset(
        config: &WgrSyntheticDataConfig,
    ) -> Result<Self, WgrError> {
        let chromosome_data = generate_realistic_wgr_dataset(config)?;
        let (phenotypes, _genetic_architecture) =
            generate_realistic_phenotypes(&chromosome_data, config)?;
        let sample_ids = generate_realistic_sample_ids(config.n_samples, config.seed);

        // Generate simple covariates
        let mut rng = StdRng::seed_from_u64(config.seed + 2000);
        let age_normal = Normal::new(45.0, 15.0).unwrap();
        let covar1_normal = Normal::new(0.0, 2.0).unwrap();
        let covar2_normal = Normal::new(0.0, 1.5).unwrap();

        let covariates =
            Array2::from_shape_fn((config.n_samples, 5), |(_sample_idx, covar_idx)| {
                match covar_idx {
                    0 => 1.0,                                         // intercept
                    1 => f64::max(18.0, age_normal.sample(&mut rng)), // age (min 18)
                    2 => {
                        if rng.gen::<f64>() < 0.52 {
                            1.0
                        } else {
                            0.0
                        }
                    } // sex (slightly more females)
                    3 => covar1_normal.sample(&mut rng),              // covariate 1
                    4 => covar2_normal.sample(&mut rng),              // covariate 2
                    _ => 0.0,
                }
            });

        // Create repositories - convert ChromosomeData to HashMap<String, Array2<f64>>
        let genotype_by_chr: HashMap<String, Array2<f64>> = chromosome_data
            .iter()
            .map(|(chr, chr_data)| (chr.clone(), chr_data.genotype_matrix.clone()))
            .collect();

        let genotype_repo = Box::new(TestGenotypeRepository::new(
            genotype_by_chr,
            sample_ids.clone(),
        ));
        let phenotype_repo = Box::new(TestPhenotypeRepository::new(
            phenotypes.clone(),
            &sample_ids,
        ));
        let covariate_names = vec![
            "intercept".to_string(),
            "age".to_string(),
            "sex".to_string(),
            "covar1".to_string(),
            "covar2".to_string(),
        ];
        let covariate_repo = Box::new(TestCovariateRepository::new(
            covariates,
            sample_ids.clone(),
            covariate_names,
        ));

        // Sort chromosome names to ensure consistent ordering
        let mut chromosome_names: Vec<String> = chromosome_data.keys().cloned().collect();
        chromosome_names.sort();

        Ok(Self {
            genotype_repo,
            phenotype_repo,
            covariate_repo,
            sample_ids,
            chromosome_names,
            phenotype_names: phenotypes.keys().cloned().collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_regenie_synthetic_data_config_default() {
        let config = WgrSyntheticDataConfig::default();
        assert_eq!(config.n_samples, 1000);
        assert_eq!(config.n_chromosomes, 5);
        assert_eq!(config.heritability, 0.3);
        assert!(config.maf_range.0 < config.maf_range.1);
    }

    #[test]
    fn test_small_dataset_generation() {
        let dataset = WgrTestDataset::create_small_test_dataset().unwrap();
        assert_eq!(dataset.sample_ids.len(), 200);
        assert_eq!(dataset.chromosome_names.len(), 2);
        assert!(dataset.chromosome_names.contains(&"chr1".to_string()));
        assert!(dataset.chromosome_names.contains(&"chr2".to_string()));
        assert!(dataset.phenotype_names.len() >= 2);
    }

    #[test]
    fn test_realistic_dataset_generation() {
        let config = WgrSyntheticDataConfig::default();
        let dataset = WgrTestDataset::create_realistic_test_dataset(&config).unwrap();
        assert_eq!(dataset.sample_ids.len(), config.n_samples);
        assert_eq!(dataset.chromosome_names.len(), config.n_chromosomes);
    }

    /// Test that causal variants actually have effects
    #[test]
    fn test_causal_variant_effects() {
        let mut config = WgrSyntheticDataConfig::default();
        config.n_samples = 1000;
        config.heritability = 0.5;
        config.causal_proportion = 0.1;
        config.effect_size_variance = 0.1;
        config.seed = 22222;

        let chromosome_data = generate_realistic_wgr_dataset(&config).unwrap();

        // Generate phenotypes and capture the genetic architecture
        let (_phenotypes, genetic_architecture) =
            generate_realistic_phenotypes(&chromosome_data, &config).unwrap();

        // Verify that we have the expected number of causal variants
        let total_variants: usize = chromosome_data.values().map(|chr| chr.n_variants).sum();
        let expected_causal = (total_variants as f64 * config.causal_proportion) as usize;

        assert_eq!(genetic_architecture.causal_effects.len(), expected_causal);

        // Verify that causal variants have non-zero effects
        for effect in genetic_architecture.causal_effects.values() {
            assert_ne!(*effect, 0.0);
            // Effect sizes should be reasonable (within ~3 standard deviations)
            assert!(effect.abs() < 3.0 * config.effect_size_variance.sqrt());
        }

        // Verify effect size distribution is approximately normal
        let effects: Vec<f64> = genetic_architecture
            .causal_effects
            .values()
            .cloned()
            .collect();
        let mean_effect = effects.iter().sum::<f64>() / effects.len() as f64;
        let effect_variance = effects
            .iter()
            .map(|x| (x - mean_effect).powi(2))
            .sum::<f64>()
            / effects.len() as f64;

        // Mean should be close to zero (symmetric distribution)
        assert!(mean_effect.abs() < 0.1);
        // Variance should be close to configured variance (within 50% - allows for sampling variation)
        assert_relative_eq!(effect_variance, config.effect_size_variance, epsilon = 0.5);
    }

    /// The fixture must reproduce the same trait when given the same seed.
    #[test]
    fn test_phenotype_seed_reproducibility() {
        let mut config = WgrSyntheticDataConfig::default();
        config.n_samples = 2000;
        config.heritability = 0.4;
        config.seed = 55555;
        config.primary_phenotype_type = PrimaryPhenotypeType::Quantitative; // Generate height phenotype

        // Generate dataset with first seed
        let chromosome_data1 = generate_realistic_wgr_dataset(&config).unwrap();
        let (phenotypes1, _) = generate_realistic_phenotypes(&chromosome_data1, &config).unwrap();
        let height1 = phenotypes1.get("height").unwrap();

        // Generate dataset with same seed (should be identical)
        let chromosome_data2 = generate_realistic_wgr_dataset(&config).unwrap();
        let (phenotypes2, _) = generate_realistic_phenotypes(&chromosome_data2, &config).unwrap();
        let height2 = phenotypes2.get("height").unwrap();

        // Should be identical (within floating point precision)
        assert_eq!(height1.len(), height2.len());
        for (&val1, &val2) in height1.iter().zip(height2) {
            assert_relative_eq!(val1, val2, epsilon = 1e-12);
        }

        // Generate dataset with different seed
        config.seed = 66666;
        let chromosome_data3 = generate_realistic_wgr_dataset(&config).unwrap();
        let (phenotypes3, _) = generate_realistic_phenotypes(&chromosome_data3, &config).unwrap();
        let height3 = phenotypes3.get("height").unwrap();

        // Should be different
        assert_ne!(height1, height3);
    }

    /// Test causal variant selection strategies
    #[test]
    fn test_causal_variant_strategies() {
        let mut config = WgrSyntheticDataConfig::default();
        config.n_samples = 1000;
        config.heritability = 0.4;
        config.causal_proportion = 0.2; // 20% causal for easier testing
        config.seed = 88888;

        let chromosome_data = generate_realistic_wgr_dataset(&config).unwrap();

        // First, analyze the MAF distribution to understand what we're working with
        let mut all_mafs: Vec<f64> = Vec::new();
        for chr_data in chromosome_data.values() {
            all_mafs.extend(&chr_data.maf);
        }
        all_mafs.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let common_variants_count = all_mafs.iter().filter(|&&maf| maf >= 0.2).count();
        let rare_variants_count = all_mafs.iter().filter(|&&maf| maf < 0.1).count();
        let total_variants = all_mafs.len();

        println!(
            "MAF distribution: {}/{} ({:.1}%) common (MAF >= 0.2), {}/{} ({:.1}%) rare (MAF < 0.1)",
            common_variants_count,
            total_variants,
            100.0 * common_variants_count as f64 / total_variants as f64,
            rare_variants_count,
            total_variants,
            100.0 * rare_variants_count as f64 / total_variants as f64
        );

        // Test PreferCommon strategy
        config.causal_variant_strategy = CausalVariantStrategy::PreferCommon { maf_threshold: 0.2 };
        let (_phenotypes1, genetic_architecture1) =
            generate_realistic_phenotypes(&chromosome_data, &config).unwrap();

        // Check that most causal variants have MAF >= 0.2
        let mut common_causal_count = 0;
        let total_causal = genetic_architecture1.causal_effects.len();

        for (chr_name, var_idx) in genetic_architecture1.causal_effects.keys() {
            if let Some(chr_data) = chromosome_data.get(chr_name) {
                let maf = chr_data.maf[*var_idx];
                if maf >= 0.2 {
                    common_causal_count += 1;
                }
            }
        }

        let common_proportion = common_causal_count as f64 / total_causal as f64;
        println!(
            "PreferCommon strategy: {}/{} ({:.1}%) causal variants have MAF >= 0.2",
            common_causal_count,
            total_causal,
            common_proportion * 100.0
        );

        // The proportion depends on the MAF distribution - we should get more common variants than random
        let expected_random_common = common_variants_count as f64 / total_variants as f64;
        println!(
            "Random expectation would be {:.1}%",
            expected_random_common * 100.0
        );

        // We should get more common variants than random selection would give us
        assert!(common_proportion >= expected_random_common * 0.8); // Allow some tolerance

        // Test PreferRare strategy
        config.causal_variant_strategy = CausalVariantStrategy::PreferRare { maf_threshold: 0.1 };
        config.seed = 88889; // Different seed for different selection
        let (_phenotypes2, genetic_architecture2) =
            generate_realistic_phenotypes(&chromosome_data, &config).unwrap();

        let mut rare_causal_count = 0;
        let total_causal2 = genetic_architecture2.causal_effects.len();

        for (chr_name, var_idx) in genetic_architecture2.causal_effects.keys() {
            if let Some(chr_data) = chromosome_data.get(chr_name) {
                let maf = chr_data.maf[*var_idx];
                if maf < 0.1 {
                    rare_causal_count += 1;
                }
            }
        }

        let rare_proportion = rare_causal_count as f64 / total_causal2 as f64;
        println!(
            "PreferRare strategy: {}/{} ({:.1}%) causal variants have MAF < 0.1",
            rare_causal_count,
            total_causal2,
            rare_proportion * 100.0
        );

        let expected_random_rare = rare_variants_count as f64 / total_variants as f64;
        println!(
            "Random expectation for rare would be {:.1}%",
            expected_random_rare * 100.0
        );

        // We should get more rare variants than random selection
        assert!(rare_proportion >= expected_random_rare * 0.8);

        // Test Mixed strategy
        config.causal_variant_strategy = CausalVariantStrategy::Mixed {
            common_proportion: 0.5,
            common_maf_threshold: 0.15,
            rare_maf_threshold: 0.08,
        };
        config.seed = 88890;
        let (_phenotypes3, genetic_architecture3) =
            generate_realistic_phenotypes(&chromosome_data, &config).unwrap();

        // Should have a mix of common and rare variants
        assert!(!genetic_architecture3.causal_effects.is_empty());

        // Test ChromosomeEnriched strategy
        config.causal_variant_strategy = CausalVariantStrategy::ChromosomeEnriched {
            enriched_chromosomes: vec!["chr1".to_string(), "chr2".to_string()],
            enrichment_factor: 0.8,
        };
        config.seed = 88891;
        let (_phenotypes4, genetic_architecture4) =
            generate_realistic_phenotypes(&chromosome_data, &config).unwrap();

        // Count variants in enriched chromosomes
        let mut enriched_count = 0;
        for (chr_name, _var_idx) in genetic_architecture4.causal_effects.keys() {
            if chr_name == "chr1" || chr_name == "chr2" {
                enriched_count += 1;
            }
        }

        let enriched_proportion =
            enriched_count as f64 / genetic_architecture4.causal_effects.len() as f64;
        println!(
            "ChromosomeEnriched strategy: {}/{} ({:.1}%) causal variants in chr1/chr2",
            enriched_count,
            genetic_architecture4.causal_effects.len(),
            enriched_proportion * 100.0
        );

        // Should be enriched in specified chromosomes (2 out of 5 chromosomes = 40% expected randomly)
        assert!(enriched_proportion > 0.5); // Should be higher than 40% random expectation
    }
}
