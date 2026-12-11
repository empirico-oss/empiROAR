//! Canonical partition column names for GWAS Hive-style partitioned output.
//!
//! These constants are the single source of truth for the partition column
//! identifiers shared between the GWAS writer side (Parquet schema, partition
//! path construction, CLI defaults) and the storage scanning / work-filter
//! side. The GWAS results Parquet schema also uses [`CHROM`] as the column
//! name for the chromosome field, matching the genotype Parquet (`chrom`)
//! and the WGR LOCO directory layout (`chrom=<CHR>/`).

pub const SAMPLE_SET_ID: &str = "sample_set_id";
pub const PHENOTYPE_ID: &str = "phenotype_id";
pub const CHROM: &str = "chrom";
/// Pheno-assoc partitions its per-pair output by the response phenotype id.
pub const RESPONSE_ID: &str = "response_id";
/// The stepwise-conditional loci per-round dataset partitions each round's
/// rows by conditioning depth (0 = unconditioned) under the sample set.
pub const CONDITION_NUM: &str = "condition_num";
/// The tiled (scatter/gather) dense GRM partitions each part's disjoint set of
/// sample rows under the sample set (`grm_part=<P>/`). Readers union all
/// `grm_part=*` back into the full lower-triangle GRM.
pub const GRM_PART: &str = "grm_part";
/// Causal inference partitions its per-pair output by the outcome trait. Both
/// the MR result table and the causal-network table use it, so a downstream
/// reader filtering to one outcome prunes files in every causal output.
pub const OUTCOME_ID: &str = "outcome_id";
/// The MR per-instrument table partitions by exposure *under* [`OUTCOME_ID`].
/// The result table itself is one row per (exposure, outcome, method) and is
/// small enough not to warrant the second level; the instrument table is one
/// row per variant per pair, which is where the fan-out actually lands.
pub const EXPOSURE_ID: &str = "exposure_id";

/// All valid partition column names. Order is not significant; the GWAS
/// writer always emits the fixed `sample_set_id / phenotype_id / chrom`
/// layout, while pheno-assoc uses `sample_set_id / response_id` and the
/// causal-inference tables use `outcome_id` (optionally `/ exposure_id`).
pub const ALL: &[&str] = &[
    SAMPLE_SET_ID,
    PHENOTYPE_ID,
    CHROM,
    RESPONSE_ID,
    GRM_PART,
    OUTCOME_ID,
    EXPOSURE_ID,
];

/// Canonical GWAS Hive partition column layout in emit order:
/// `sample_set_id / phenotype_id / chrom`. This is the single source of
/// truth shared between the GWAS writer side (Parquet schema, partition
/// path construction, run metadata) and the storage scanning / work-filter
/// side. There is no CLI override for this layout.
pub const GWAS_PARTITION_COLUMNS: &[&str] = &[SAMPLE_SET_ID, PHENOTYPE_ID, CHROM];

/// Variant-qc Hive layout in emit order: `sample_set_id / chrom`.
///
/// The same two columns ROAR uses for a genotype dataset, without a phenotype
/// level. Append modes decide per `(sample_set_id, chrom)` directory.
pub const VARIANT_QC_PARTITION_COLUMNS: &[&str] = &[SAMPLE_SET_ID, CHROM];

/// Sample-qc rows are per sample, not per variant, so the only level is the
/// sample set. Append modes decide per `sample_set_id` directory.
pub const SAMPLE_QC_PARTITION_COLUMNS: &[&str] = &[SAMPLE_SET_ID];

/// Owned `Vec<String>` form of [`GWAS_PARTITION_COLUMNS`] for call sites
/// that need owned partition column names (e.g. `PartitionConfig`,
/// `compute_skip_manifest`, run metadata). The const slice
/// [`GWAS_PARTITION_COLUMNS`] should be preferred where a `&[&str]` suffices
/// (e.g. logging) to avoid allocation; call sites here are infrequent (at
/// most once per GWAS run), so per-call allocation is negligible.
pub fn gwas_partition_column_names() -> Vec<String> {
    GWAS_PARTITION_COLUMNS
        .iter()
        .map(|c| c.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// `PartitionConfig::new` rejects any column absent from [`ALL`], so a new
    /// partition column that is declared but not listed here is silently
    /// unusable: the write path fails at run time rather than compile time.
    #[test]
    fn causal_inference_columns_are_in_the_canonical_vocabulary() {
        assert!(ALL.contains(&OUTCOME_ID));
        assert!(ALL.contains(&EXPOSURE_ID));
    }

    /// A duplicate entry would make `ALL.join(", ")` in the rejection message
    /// misleading and hints that two analyses picked the same name for
    /// different meanings.
    #[test]
    fn all_has_no_duplicates() {
        let unique: HashSet<&str> = ALL.iter().copied().collect();
        assert_eq!(unique.len(), ALL.len(), "duplicate entry in ALL: {ALL:?}");
    }

    /// The GWAS layout is a subset of the vocabulary, in a fixed emit order.
    #[test]
    fn gwas_layout_is_drawn_from_the_canonical_vocabulary() {
        for column in GWAS_PARTITION_COLUMNS {
            assert!(ALL.contains(column), "{column} missing from ALL");
        }
        assert_eq!(
            gwas_partition_column_names(),
            vec!["sample_set_id", "phenotype_id", "chrom"]
        );
    }

    #[test]
    fn variant_qc_layout_is_sample_set_then_chrom() {
        assert_eq!(VARIANT_QC_PARTITION_COLUMNS, &["sample_set_id", "chrom"]);
        for column in VARIANT_QC_PARTITION_COLUMNS {
            assert!(ALL.contains(column), "{column} missing from ALL");
        }
    }

    #[test]
    fn sample_qc_layout_is_sample_set_only() {
        assert_eq!(SAMPLE_QC_PARTITION_COLUMNS, &["sample_set_id"]);
        for column in SAMPLE_QC_PARTITION_COLUMNS {
            assert!(ALL.contains(column), "{column} missing from ALL");
        }
    }
}
