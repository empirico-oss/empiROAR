use empiroar_identity::variant_utils::{VariantFilter, VariantFilterCriteria, VariantType};
use std::collections::HashSet;

#[cfg(test)]
mod variant_filtering_tests {
    use super::*;

    #[test]
    fn test_variant_id_parsing() {
        // Test valid variant ID
        let variant_id = "chr21:35051694:C:T";
        let parsed = VariantFilter::parse_variant_id(variant_id);
        assert!(parsed.is_some());

        let (chrom, pos, ref_allele, alt_allele) = parsed.unwrap();
        assert_eq!(chrom, "chr21");
        assert_eq!(pos, 35051694);
        assert_eq!(ref_allele, "C");
        assert_eq!(alt_allele, "T");
    }

    #[test]
    fn test_variant_id_parsing_invalid() {
        // Test invalid variant ID formats
        assert!(VariantFilter::parse_variant_id("invalid_format").is_none());
        assert!(VariantFilter::parse_variant_id("chr21:invalid:C:T").is_none());
        assert!(VariantFilter::parse_variant_id("chr21:123:C").is_none());
        assert!(VariantFilter::parse_variant_id("").is_none());
    }

    #[test]
    fn test_variant_id_parsing_allows_colon_in_alt_suffix() {
        let parsed = VariantFilter::parse_variant_id("chr21:35051694:C:T:sub");
        assert!(parsed.is_some());
        let (chrom, pos, ref_allele, alt_allele) = parsed.unwrap();
        assert_eq!(chrom, "chr21");
        assert_eq!(pos, 35051694);
        assert_eq!(ref_allele, "C");
        assert_eq!(alt_allele, "T:sub");
    }

    #[test]
    fn test_variant_type_classification() {
        // Test SNV
        let variant_type = VariantFilterCriteria::classify_variant_type("A", "T");
        assert_eq!(variant_type, VariantType::Snv);

        // Test insertion
        let variant_type = VariantFilterCriteria::classify_variant_type("A", "ATG");
        assert_eq!(variant_type, VariantType::Insertion);

        // Test deletion
        let variant_type = VariantFilterCriteria::classify_variant_type("ATG", "A");
        assert_eq!(variant_type, VariantType::Deletion);

        // Test MNV
        let variant_type = VariantFilterCriteria::classify_variant_type("AT", "GC");
        assert_eq!(variant_type, VariantType::Mnv);

        // Test complex
        let variant_type = VariantFilterCriteria::classify_variant_type("AT", "CGT");
        assert_eq!(variant_type, VariantType::Complex);
    }

    #[test]
    fn test_variant_ids_filter() {
        let mut variant_ids = HashSet::new();
        variant_ids.insert("chr21:35051694:C:T".to_string());
        variant_ids.insert("chr22:40051694:G:A".to_string());

        let filter = VariantFilter::VariantIds(variant_ids);

        // Should match
        assert!(filter.matches_variant("chr21:35051694:C:T"));
        assert!(filter.matches_variant("chr22:40051694:G:A"));

        // Should not match
        assert!(!filter.matches_variant("chr21:35051695:C:T"));
        assert!(!filter.matches_variant("chr23:40051694:G:A"));
    }

    #[test]
    fn test_position_range_filter() {
        let filter = VariantFilter::PositionRange {
            chromosome: "chr21".to_string(),
            start_pos: 35000000,
            end_pos: 36000000,
        };

        // Should match - within range
        assert!(filter.matches_variant("chr21:35051694:C:T"));
        assert!(filter.matches_variant("chr21:35999999:G:A"));

        // Should not match - outside range
        assert!(!filter.matches_variant("chr21:34999999:C:T"));
        assert!(!filter.matches_variant("chr21:36000001:G:A"));

        // Should not match - wrong chromosome
        assert!(!filter.matches_variant("chr22:35051694:C:T"));
    }

    #[test]
    fn test_criteria_filter_chromosomes() {
        let mut chromosomes = HashSet::new();
        chromosomes.insert("chr21".to_string());
        chromosomes.insert("chr22".to_string());

        let criteria = VariantFilterCriteria::new()
            .with_chromosomes(vec!["chr21".to_string(), "chr22".to_string()]);

        let filter = VariantFilter::Criteria(criteria);

        // Should match
        assert!(filter.matches_variant("chr21:35051694:C:T"));
        assert!(filter.matches_variant("chr22:40051694:G:A"));

        // Should not match
        assert!(!filter.matches_variant("chr23:35051694:C:T"));
    }

    #[test]
    fn test_criteria_filter_variant_types() {
        let criteria = VariantFilterCriteria::new().with_variant_types(vec![VariantType::Snv]);

        let filter = VariantFilter::Criteria(criteria);

        // Should match - SNV
        assert!(filter.matches_variant("chr21:35051694:C:T"));
        assert!(filter.matches_variant("chr21:35051695:A:G"));

        // Should not match - insertion
        assert!(!filter.matches_variant("chr21:35051696:C:CTG"));

        // Should not match - deletion
        assert!(!filter.matches_variant("chr21:35051697:CTG:C"));
    }

    #[test]
    fn test_criteria_filter_biallelic() {
        let criteria = VariantFilterCriteria::new().with_biallelic_only(true);

        let filter = VariantFilter::Criteria(criteria);

        // Should match - biallelic
        assert!(filter.matches_variant("chr21:35051694:C:T"));

        // Should not match - multiallelic (comma in alt allele)
        assert!(!filter.matches_variant("chr21:35051694:C:T,G"));
    }

    #[test]
    fn test_criteria_filter_ref_alt_alleles() {
        let criteria = VariantFilterCriteria::new()
            .with_ref_alleles(vec!["C".to_string()])
            .with_alt_alleles(vec!["T".to_string(), "G".to_string()]);

        let filter = VariantFilter::Criteria(criteria);

        // Should match
        assert!(filter.matches_variant("chr21:35051694:C:T"));
        assert!(filter.matches_variant("chr21:35051695:C:G"));

        // Should not match - wrong ref allele
        assert!(!filter.matches_variant("chr21:35051696:A:T"));

        // Should not match - wrong alt allele
        assert!(!filter.matches_variant("chr21:35051697:C:A"));
    }

    #[test]
    fn test_criteria_filter_position_ranges() {
        let criteria = VariantFilterCriteria::new()
            .with_position_range("chr21".to_string(), 35000000, 36000000)
            .with_position_range("chr22".to_string(), 40000000, 41000000);

        let filter = VariantFilter::Criteria(criteria);

        // Should match - first range
        assert!(filter.matches_variant("chr21:35051694:C:T"));

        // Should match - second range
        assert!(filter.matches_variant("chr22:40051694:G:A"));

        // Should not match - outside ranges
        assert!(!filter.matches_variant("chr21:36000001:C:T"));
        assert!(!filter.matches_variant("chr22:41000001:G:A"));
        assert!(!filter.matches_variant("chr23:35051694:C:T"));
    }

    #[test]
    fn test_criteria_filter_combined() {
        // Test combining multiple criteria (AND logic)
        let criteria = VariantFilterCriteria::new()
            .with_chromosomes(vec!["chr21".to_string()])
            .with_variant_types(vec![VariantType::Snv])
            .with_biallelic_only(true);

        let filter = VariantFilter::Criteria(criteria);

        // Should match - meets all criteria
        assert!(filter.matches_variant("chr21:35051694:C:T"));

        // Should not match - wrong chromosome
        assert!(!filter.matches_variant("chr22:35051694:C:T"));

        // Should not match - not SNV
        assert!(!filter.matches_variant("chr21:35051694:C:CTG"));

        // Should not match - multiallelic
        assert!(!filter.matches_variant("chr21:35051694:C:T,G"));
    }

    #[test]
    fn test_convenience_filters() {
        // Test SNVs only filter
        let filter = VariantFilter::snvs_only();
        assert!(filter.matches_variant("chr21:35051694:C:T"));
        assert!(!filter.matches_variant("chr21:35051694:C:CTG"));

        // Test chromosome filter
        let filter = VariantFilter::chromosome("chr21".to_string());
        assert!(filter.matches_variant("chr21:35051694:C:T"));
        assert!(!filter.matches_variant("chr22:35051694:C:T"));

        // Test biallelic only filter
        let filter = VariantFilter::biallelic_only();
        assert!(filter.matches_variant("chr21:35051694:C:T"));
        assert!(!filter.matches_variant("chr21:35051694:C:T,G"));

        // Test indels only filter
        let filter = VariantFilter::indels_only();
        assert!(filter.matches_variant("chr21:35051694:C:CTG")); // insertion
        assert!(filter.matches_variant("chr21:35051694:CTG:C")); // deletion
        assert!(!filter.matches_variant("chr21:35051694:C:T")); // SNV
    }

    #[test]
    fn test_filter_cloning() {
        // Test that filters can be cloned
        let original = VariantFilter::VariantIds({
            let mut ids = HashSet::new();
            ids.insert("chr21:35051694:C:T".to_string());
            ids
        });

        let cloned = original.clone();

        // Both should work the same
        assert!(original.matches_variant("chr21:35051694:C:T"));
        assert!(cloned.matches_variant("chr21:35051694:C:T"));
        assert!(!original.matches_variant("chr22:35051694:C:T"));
        assert!(!cloned.matches_variant("chr22:35051694:C:T"));
    }

    #[test]
    fn test_filter_from_methods() {
        // Test from_variant_ids
        let filter = VariantFilter::from_variant_ids(vec![
            "chr21:35051694:C:T".to_string(),
            "chr22:40051694:G:A".to_string(),
        ]);
        assert!(filter.matches_variant("chr21:35051694:C:T"));
        assert!(!filter.matches_variant("chr23:35051694:C:T"));

        // Test from_position_range
        let filter = VariantFilter::from_position_range("chr21".to_string(), 35000000, 36000000);
        assert!(filter.matches_variant("chr21:35051694:C:T"));
        assert!(!filter.matches_variant("chr21:36000001:C:T"));
    }
}
