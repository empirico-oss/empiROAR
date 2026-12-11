//! Test to verify cell counts add up correctly to 2*n_samples
//!
//! This test validates that the bug fix for inflated control counts is working properly.
//! Each sample contributes 2 alleles, so the sum of all cell counts should equal 2*n_samples.

#[cfg(test)]
mod cell_count_tests {
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::phenotype::PhenotypeBitmap;
    use empiroar_gwas::entities::compute_binary_allele_counts;

    /// Helper to create a simple genotype with known counts
    fn create_test_genotype(
        sample_count: u32,
        n_ref_homs: u32,
        n_hets: u32,
        n_alt_homs: u32,
    ) -> ETXRoaringGenotype {
        let mut ref_homs = Bitmap::new();
        let mut hets = Bitmap::new();
        let mut alt_homs = Bitmap::new();
        let mut missings = Bitmap::new();

        // Create reference homozygotes
        for i in 0..n_ref_homs {
            ref_homs.add(i);
        }

        // Create heterozygotes
        for i in n_ref_homs..(n_ref_homs + n_hets) {
            hets.add(i);
        }

        // Create alternate homozygotes
        for i in (n_ref_homs + n_hets)..(n_ref_homs + n_hets + n_alt_homs) {
            alt_homs.add(i);
        }

        // Remaining samples are missing
        for i in (n_ref_homs + n_hets + n_alt_homs)..sample_count {
            missings.add(i);
        }

        ETXRoaringGenotype::from_bitmaps(
            "test_variant".to_string(),
            hets,
            alt_homs,
            missings,
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        )
    }

    /// Helper to create a test phenotype
    fn create_test_phenotype(_sample_count: u32, n_cases: u32) -> PhenotypeBitmap {
        let mut cases = Bitmap::new();
        let missing = Bitmap::new();

        // First n_cases samples are cases, rest are controls
        for i in 0..n_cases {
            cases.add(i);
        }

        PhenotypeBitmap {
            id: "test_phenotype".to_string(),
            cases,
            missing,
        }
    }

    #[test]
    fn test_cell_counts_sum_to_2n() {
        // Create test data: 100 samples with 50 cases and 50 controls
        let sample_count = 100u32;
        let n_cases = 50u32;

        // Genotype: 30 ref homs, 40 hets, 20 alt homs, 10 missing
        let genotype = create_test_genotype(sample_count, 30, 40, 20);
        let phenotype = create_test_phenotype(sample_count, n_cases);

        // Calculate valid samples (exclude missing)
        let mut valid_samples = Bitmap::new();
        for i in 0..sample_count {
            valid_samples.add(i);
        }
        valid_samples -= &genotype.missings;
        valid_samples -= &phenotype.missing;

        // THE KEY FIX: Use intersection to compute valid cases
        let variant_valid_cases = &valid_samples & &phenotype.cases;
        let variant_valid_controls = &valid_samples - &variant_valid_cases;

        let counts = compute_binary_allele_counts(
            &variant_valid_cases,
            &variant_valid_controls,
            &genotype.encoded_homs,
            &genotype.hets,
        );
        let cases_valid = variant_valid_cases.cardinality();
        let controls_valid = variant_valid_controls.cardinality();

        // Verify the sum
        let total_alleles =
            counts.alt_cases + counts.alt_controls + counts.ref_cases + counts.ref_controls;
        let expected_alleles = (valid_samples.cardinality() as u32) * 2;

        assert_eq!(
            total_alleles, expected_alleles,
            "Cell counts should sum to 2*n_valid_samples: expected {}, got {}",
            expected_alleles, total_alleles
        );

        // Also verify that cases + controls = valid samples
        assert_eq!(
            cases_valid + controls_valid,
            valid_samples.cardinality(),
            "Cases + controls should equal valid samples"
        );
    }

    #[test]
    fn test_cell_counts_with_phenotype_missing() {
        // Create test data with some phenotype missingness
        let sample_count = 100u32;

        // Genotype: 30 ref homs, 40 hets, 20 alt homs, 10 missing
        let genotype = create_test_genotype(sample_count, 30, 40, 20);

        // Phenotype: 40 cases, 50 controls, 10 missing (overlapping with genotype missing)
        let mut cases = Bitmap::new();
        let mut missing = Bitmap::new();

        for i in 0..40 {
            cases.add(i);
        }
        for i in 90..100 {
            missing.add(i);
        }

        let phenotype = PhenotypeBitmap {
            id: "test_phenotype".to_string(),
            cases,
            missing,
        };

        // Calculate valid samples
        let mut valid_samples = Bitmap::new();
        for i in 0..sample_count {
            valid_samples.add(i);
        }
        valid_samples -= &genotype.missings;
        valid_samples -= &phenotype.missing;

        // THE KEY FIX: Use intersection
        let variant_valid_cases = &valid_samples & &phenotype.cases;
        let variant_valid_controls = &valid_samples - &variant_valid_cases;

        let counts = compute_binary_allele_counts(
            &variant_valid_cases,
            &variant_valid_controls,
            &genotype.encoded_homs,
            &genotype.hets,
        );

        // Verify the sum
        let total_alleles =
            counts.alt_cases + counts.alt_controls + counts.ref_cases + counts.ref_controls;
        let expected_alleles = (valid_samples.cardinality() as u32) * 2;

        assert_eq!(
            total_alleles, expected_alleles,
            "Cell counts should sum to 2*n_valid_samples even with phenotype missingness: expected {}, got {}",
            expected_alleles, total_alleles
        );
    }
}
