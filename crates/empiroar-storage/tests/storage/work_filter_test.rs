//! Tests for PartitionWorkFilter and compute_skip_manifest.

use empiroar_storage::PartitionWorkFilter;

fn create_test_filter(existing: &[&str], columns: &[&str]) -> PartitionWorkFilter {
    PartitionWorkFilter::new(
        existing.iter().map(|s| s.to_string()).collect(),
        columns.iter().map(|s| s.to_string()).collect(),
    )
}

// ==================== PartitionWorkFilter Tests ====================

#[test]
fn test_build_partition_key_all_columns() {
    let filter = create_test_filter(&[], &["sample_set_id", "chrom", "phenotype_id"]);

    let key = filter.build_partition_key("EUR", "1", "pheno1");
    assert_eq!(key, "sample_set_id=EUR/chrom=1/phenotype_id=pheno1");
}

#[test]
fn test_build_partition_key_two_columns() {
    let filter = create_test_filter(&[], &["chrom", "phenotype_id"]);

    let key = filter.build_partition_key("EUR", "1", "pheno1");
    assert_eq!(key, "chrom=1/phenotype_id=pheno1");
}

#[test]
fn test_build_partition_key_single_column() {
    let filter = create_test_filter(&[], &["phenotype_id"]);

    let key = filter.build_partition_key("EUR", "1", "pheno1");
    assert_eq!(key, "phenotype_id=pheno1");
}

#[test]
fn existing_work_is_complement_of_remaining_work() {
    let filter = create_test_filter(
        &[
            "sample_set_id=EUR/chrom=1/phenotype_id=pheno1",
            "sample_set_id=AFR/chrom=2/phenotype_id=pheno2",
            "sample_set_id=other/chrom=9/phenotype_id=unrelated",
        ],
        &["sample_set_id", "chrom", "phenotype_id"],
    );
    let sample_sets = vec!["EUR".to_string(), "AFR".to_string()];
    let chromosomes = vec!["1".to_string(), "2".to_string()];
    let phenotypes = vec!["pheno1".to_string(), "pheno2".to_string()];

    let existing = filter.existing_work(&sample_sets, &chromosomes, &phenotypes);
    let remaining = filter.compute_remaining_work(&sample_sets, &chromosomes, &phenotypes);
    let mut remaining_keys = Vec::new();
    for (sample_set, chroms) in &remaining {
        for (chrom, phenos) in chroms {
            for phenotype in phenos {
                remaining_keys.push(filter.build_partition_key(sample_set, chrom, phenotype));
            }
        }
    }

    assert_eq!(
        existing,
        vec![
            "sample_set_id=EUR/chrom=1/phenotype_id=pheno1".to_string(),
            "sample_set_id=AFR/chrom=2/phenotype_id=pheno2".to_string(),
        ]
    );
    assert_eq!(existing.len() + remaining_keys.len(), 8);
    for key in &existing {
        assert!(
            !remaining_keys.contains(key),
            "{key} is both existing and remaining"
        );
    }
}

#[test]
fn test_partition_exists() {
    let filter = create_test_filter(
        &["sample_set_id=EUR/chrom=1/phenotype_id=pheno1"],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    assert!(filter.partition_exists("EUR", "1", "pheno1"));
    assert!(!filter.partition_exists("EUR", "1", "pheno2"));
    assert!(!filter.partition_exists("EUR", "2", "pheno1"));
    assert!(!filter.partition_exists("AFR", "1", "pheno1"));
}

#[test]
fn test_compute_remaining_work_full_coverage() {
    // All partitions exist
    let filter = create_test_filter(
        &[
            "sample_set_id=EUR/chrom=1/phenotype_id=pheno1",
            "sample_set_id=EUR/chrom=1/phenotype_id=pheno2",
        ],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["EUR".to_string()];
    let chromosomes = vec!["1".to_string()];
    let phenotypes = vec!["pheno1".to_string(), "pheno2".to_string()];

    let manifest = filter.compute_remaining_work(&sample_sets, &chromosomes, &phenotypes);

    assert!(
        manifest.is_empty(),
        "Manifest should be empty when all partitions exist"
    );
}

#[test]
fn test_compute_remaining_work_partial_coverage() {
    // Only some partitions exist
    let filter = create_test_filter(
        &["sample_set_id=EUR/chrom=1/phenotype_id=pheno1"],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["EUR".to_string()];
    let chromosomes = vec!["1".to_string(), "2".to_string()];
    let phenotypes = vec!["pheno1".to_string(), "pheno2".to_string()];

    let manifest = filter.compute_remaining_work(&sample_sets, &chromosomes, &phenotypes);

    // EUR should have work
    assert!(manifest.contains_key("EUR"));
    let eur_map = manifest.get("EUR").unwrap();

    // Chr 1 should only have pheno2 (pheno1 exists)
    let chr1_phenos = eur_map.get("1").unwrap();
    assert_eq!(chr1_phenos, &vec!["pheno2".to_string()]);

    // Chr 2 should have both phenotypes
    let chr2_phenos = eur_map.get("2").unwrap();
    assert_eq!(chr2_phenos.len(), 2);
    assert!(chr2_phenos.contains(&"pheno1".to_string()));
    assert!(chr2_phenos.contains(&"pheno2".to_string()));
}

#[test]
fn test_compute_remaining_work_multiple_sample_sets() {
    let filter = create_test_filter(
        &[
            "sample_set_id=EUR/chrom=1/phenotype_id=pheno1",
            "sample_set_id=EUR/chrom=1/phenotype_id=pheno2",
            // AFR has no existing partitions
        ],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["EUR".to_string(), "AFR".to_string()];
    let chromosomes = vec!["1".to_string()];
    let phenotypes = vec!["pheno1".to_string(), "pheno2".to_string()];

    let manifest = filter.compute_remaining_work(&sample_sets, &chromosomes, &phenotypes);

    // EUR should have no work (all exist)
    assert!(!manifest.contains_key("EUR"));

    // AFR should have all work
    assert!(manifest.contains_key("AFR"));
    let afr_map = manifest.get("AFR").unwrap();
    let chr1_phenos = afr_map.get("1").unwrap();
    assert_eq!(chr1_phenos.len(), 2);
}

#[test]
fn test_work_summary() {
    let filter = create_test_filter(
        &[
            "sample_set_id=EUR/chrom=1/phenotype_id=pheno1",
            "sample_set_id=EUR/chrom=2/phenotype_id=pheno1",
        ],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["EUR".to_string(), "AFR".to_string()];
    let chromosomes = vec!["1".to_string(), "2".to_string()];
    let phenotypes = vec!["pheno1".to_string(), "pheno2".to_string()];

    let summary = filter.work_summary(&sample_sets, &chromosomes, &phenotypes);

    // Total: 2 sample_sets * 2 chromosomes * 2 phenotypes = 8
    assert_eq!(summary.total_combinations, 8);
    // Existing: 2 (EUR/1/pheno1, EUR/2/pheno1)
    assert_eq!(summary.existing_combinations, 2);
    // Remaining: 8 - 2 = 6
    assert_eq!(summary.remaining_combinations, 6);
    // Both sample sets have remaining work
    assert_eq!(summary.sample_sets_with_work, 2);
}

#[test]
fn test_work_summary_all_complete() {
    let filter = create_test_filter(
        &["sample_set_id=EUR/chrom=1/phenotype_id=pheno1"],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["EUR".to_string()];
    let chromosomes = vec!["1".to_string()];
    let phenotypes = vec!["pheno1".to_string()];

    let summary = filter.work_summary(&sample_sets, &chromosomes, &phenotypes);

    assert_eq!(summary.total_combinations, 1);
    assert_eq!(summary.existing_combinations, 1);
    assert_eq!(summary.remaining_combinations, 0);
    assert_eq!(summary.sample_sets_with_work, 0);
}

// ==================== Multi-dimensional PartitionWorkFilter Tests ====================

#[test]
fn test_partial_chromosome_coverage_allows_remaining() {
    // chr1/pheno1 exists; pheno1 should still appear in remaining work for chr2 through chr5.
    let filter = create_test_filter(
        &["sample_set_id=EUR/chrom=chr1/phenotype_id=pheno1"],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["EUR".to_string()];
    let chromosomes: Vec<String> = (1..=5).map(|i| format!("chr{}", i)).collect();
    let phenotypes = vec!["pheno1".to_string()];

    let manifest = filter.compute_remaining_work(&sample_sets, &chromosomes, &phenotypes);

    let eur = manifest.get("EUR").unwrap();
    assert!(
        !eur.contains_key("chr1"),
        "chr1/pheno1 exists, should have no remaining work"
    );
    for chr in &["chr2", "chr3", "chr4", "chr5"] {
        let remaining = eur
            .get(*chr)
            .unwrap_or_else(|| panic!("{} should have remaining work", chr));
        assert_eq!(remaining, &vec!["pheno1".to_string()]);
    }
}

#[test]
fn test_multi_sample_set_multi_chrom_multi_pheno_remaining_work() {
    // 2 sample sets x 3 chromosomes x 3 phenotypes = 18 total combinations.
    // Scattered existing: EUR/chr1/pheno1, EUR/chr2/pheno2, AFR/chr3/pheno3
    // Remaining: 18 - 3 = 15
    let filter = create_test_filter(
        &[
            "sample_set_id=EUR/chrom=chr1/phenotype_id=pheno1",
            "sample_set_id=EUR/chrom=chr2/phenotype_id=pheno2",
            "sample_set_id=AFR/chrom=chr3/phenotype_id=pheno3",
        ],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["EUR".to_string(), "AFR".to_string()];
    let chromosomes = vec!["chr1".to_string(), "chr2".to_string(), "chr3".to_string()];
    let phenotypes = vec![
        "pheno1".to_string(),
        "pheno2".to_string(),
        "pheno3".to_string(),
    ];

    let manifest = filter.compute_remaining_work(&sample_sets, &chromosomes, &phenotypes);

    // EUR/chr1: pheno2, pheno3 remain (pheno1 exists)
    let eur = manifest.get("EUR").unwrap();
    let eur_chr1 = eur.get("chr1").unwrap();
    assert_eq!(eur_chr1.len(), 2);
    assert!(!eur_chr1.contains(&"pheno1".to_string()));

    // EUR/chr2: pheno1, pheno3 remain (pheno2 exists)
    let eur_chr2 = eur.get("chr2").unwrap();
    assert_eq!(eur_chr2.len(), 2);
    assert!(!eur_chr2.contains(&"pheno2".to_string()));

    // EUR/chr3: all 3 remain
    let eur_chr3 = eur.get("chr3").unwrap();
    assert_eq!(eur_chr3.len(), 3);

    // AFR/chr3: pheno1, pheno2 remain (pheno3 exists)
    let afr = manifest.get("AFR").unwrap();
    let afr_chr3 = afr.get("chr3").unwrap();
    assert_eq!(afr_chr3.len(), 2);
    assert!(!afr_chr3.contains(&"pheno3".to_string()));

    // AFR/chr1, AFR/chr2: all 3 remain
    assert_eq!(afr.get("chr1").unwrap().len(), 3);
    assert_eq!(afr.get("chr2").unwrap().len(), 3);

    let summary = filter.work_summary(&sample_sets, &chromosomes, &phenotypes);
    assert_eq!(summary.total_combinations, 18);
    assert_eq!(summary.existing_combinations, 3);
    assert_eq!(summary.remaining_combinations, 15);
    assert_eq!(summary.sample_sets_with_work, 2);
}

#[test]
fn test_multi_sample_set_independent_coverage() {
    // EUR has chr1/pheno1 done; AFR has chr2/pheno1 done.
    // Each sample set's remaining work should be independent.
    let filter = create_test_filter(
        &[
            "sample_set_id=EUR/chrom=chr1/phenotype_id=pheno1",
            "sample_set_id=AFR/chrom=chr2/phenotype_id=pheno1",
        ],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["EUR".to_string(), "AFR".to_string()];
    let chromosomes = vec!["chr1".to_string(), "chr2".to_string()];
    let phenotypes = vec!["pheno1".to_string()];

    let manifest = filter.compute_remaining_work(&sample_sets, &chromosomes, &phenotypes);

    // EUR: chr2/pheno1 remaining (chr1/pheno1 exists)
    let eur = manifest.get("EUR").unwrap();
    assert!(!eur.contains_key("chr1"));
    assert_eq!(eur.get("chr2").unwrap(), &vec!["pheno1".to_string()]);

    // AFR: chr1/pheno1 remaining (chr2/pheno1 exists)
    let afr = manifest.get("AFR").unwrap();
    assert_eq!(afr.get("chr1").unwrap(), &vec!["pheno1".to_string()]);
    assert!(!afr.contains_key("chr2"));
}

#[test]
fn test_all_chroms_complete_for_one_phenotype_only() {
    // pheno1: all chroms done. pheno2: nothing done.
    let filter = create_test_filter(
        &[
            "sample_set_id=EUR/chrom=chr1/phenotype_id=pheno1",
            "sample_set_id=EUR/chrom=chr2/phenotype_id=pheno1",
            "sample_set_id=EUR/chrom=chr3/phenotype_id=pheno1",
        ],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["EUR".to_string()];
    let chromosomes = vec!["chr1".to_string(), "chr2".to_string(), "chr3".to_string()];
    let phenotypes = vec!["pheno1".to_string(), "pheno2".to_string()];

    let manifest = filter.compute_remaining_work(&sample_sets, &chromosomes, &phenotypes);

    let eur = manifest.get("EUR").unwrap();
    // Every chromosome should have only pheno2 remaining
    for chr in &["chr1", "chr2", "chr3"] {
        let remaining = eur.get(*chr).unwrap();
        assert_eq!(remaining, &vec!["pheno2".to_string()]);
    }
}

#[test]
fn test_single_missing_chromosome_detected() {
    // All done except chr3/pheno1.
    let filter = create_test_filter(
        &[
            "sample_set_id=EUR/chrom=chr1/phenotype_id=pheno1",
            "sample_set_id=EUR/chrom=chr2/phenotype_id=pheno1",
        ],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["EUR".to_string()];
    let chromosomes = vec!["chr1".to_string(), "chr2".to_string(), "chr3".to_string()];
    let phenotypes = vec!["pheno1".to_string()];

    let manifest = filter.compute_remaining_work(&sample_sets, &chromosomes, &phenotypes);

    let eur = manifest.get("EUR").unwrap();
    assert!(!eur.contains_key("chr1"));
    assert!(!eur.contains_key("chr2"));
    let chr3_remaining = eur.get("chr3").unwrap();
    assert_eq!(chr3_remaining, &vec!["pheno1".to_string()]);

    let summary = filter.work_summary(&sample_sets, &chromosomes, &phenotypes);
    assert_eq!(summary.remaining_combinations, 1);
}

#[test]
fn test_work_summary_multi_dimensional() {
    // 3 sample sets x 4 chromosomes x 2 phenotypes = 24 total.
    // 6 existing partitions scattered across dimensions.
    let filter = create_test_filter(
        &[
            "sample_set_id=EUR/chrom=chr1/phenotype_id=pheno1",
            "sample_set_id=EUR/chrom=chr2/phenotype_id=pheno1",
            "sample_set_id=AFR/chrom=chr1/phenotype_id=pheno1",
            "sample_set_id=AFR/chrom=chr1/phenotype_id=pheno2",
            "sample_set_id=EAS/chrom=chr3/phenotype_id=pheno2",
            "sample_set_id=EAS/chrom=chr4/phenotype_id=pheno2",
        ],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["EUR".to_string(), "AFR".to_string(), "EAS".to_string()];
    let chromosomes = vec![
        "chr1".to_string(),
        "chr2".to_string(),
        "chr3".to_string(),
        "chr4".to_string(),
    ];
    let phenotypes = vec!["pheno1".to_string(), "pheno2".to_string()];

    let summary = filter.work_summary(&sample_sets, &chromosomes, &phenotypes);
    assert_eq!(summary.total_combinations, 24);
    assert_eq!(summary.existing_combinations, 6);
    assert_eq!(summary.remaining_combinations, 18);
    assert_eq!(summary.sample_sets_with_work, 3);
}

// Caller-contract tests for the BT+QT union (regression guards for QT skip-existing)

#[test]
fn test_compute_remaining_work_qt_only_one_existing() {
    // QT-only run: caller passes a single QT phenotype id. One (sample_set, chr,
    // qt_pheno) is already on disk. The manifest must contain remaining (chr)
    // entries so the runner does not bail out.
    let filter = create_test_filter(
        &["sample_set_id=all_samples/chrom=chr1/phenotype_id=qt_height"],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["all_samples".to_string()];
    let chromosomes = vec!["chr1".to_string(), "chr2".to_string()];
    let phenotypes = vec!["qt_height".to_string()];

    let manifest = filter.compute_remaining_work(&sample_sets, &chromosomes, &phenotypes);

    let work = manifest
        .get("all_samples")
        .expect("all_samples should have remaining work");
    assert!(
        !work.contains_key("chr1"),
        "chr1/qt_height already exists; should not appear in remaining work"
    );
    assert_eq!(
        work.get("chr2").expect("chr2 should remain"),
        &vec!["qt_height".to_string()],
    );
}

#[test]
fn test_compute_remaining_work_mixed_bt_qt_excludes_only_listed() {
    // Mixed BT+QT run: caller passes both bt_t2d and qt_height. Only one BT
    // triplet exists. The manifest must list the QT phenotype for both
    // chromosomes so the QT result-retain step does not drop QT rows.
    let filter = create_test_filter(
        &["sample_set_id=all_samples/chrom=chr1/phenotype_id=bt_t2d"],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let sample_sets = vec!["all_samples".to_string()];
    let chromosomes = vec!["chr1".to_string(), "chr2".to_string()];
    let phenotypes = vec!["bt_t2d".to_string(), "qt_height".to_string()];

    let manifest = filter.compute_remaining_work(&sample_sets, &chromosomes, &phenotypes);

    let work = manifest
        .get("all_samples")
        .expect("all_samples should have remaining work");

    let chr1 = work.get("chr1").expect("chr1 should still need qt_height");
    assert_eq!(chr1, &vec!["qt_height".to_string()]);

    let chr2 = work.get("chr2").expect("chr2 should need both phenotypes");
    let mut chr2_sorted = chr2.clone();
    chr2_sorted.sort();
    assert_eq!(
        chr2_sorted,
        vec!["bt_t2d".to_string(), "qt_height".to_string()],
    );
}

// ==================== compute_skip_manifest Tests ====================

/// The review contract: one caller-built [`PartitionWorkFilter`]
/// serves every consumer of the scan by reference — the exact conflict
/// enumeration (`existing_work`) and the skip manifest
/// (`compute_skip_manifest`) — so the scanned set is neither cloned nor
/// consumed per consumer. The two answers must be exact complements over
/// the same planned cross product.
#[test]
fn compute_skip_manifest_borrows_one_filter_for_conflicts_and_manifest() {
    use empiroar_storage::{compute_skip_manifest, WriteMode};

    let filter = create_test_filter(
        &[
            "sample_set_id=EUR/chrom=1/phenotype_id=p1",
            // Not in the planned cross product below: a partition outside
            // the plan is neither a conflict nor skipped work.
            "sample_set_id=other/chrom=9/phenotype_id=unrelated",
        ],
        &["sample_set_id", "chrom", "phenotype_id"],
    );
    let sample_sets = vec!["EUR".to_string(), "AFR".to_string()];
    let chromosomes = vec!["1".to_string(), "2".to_string()];
    let phenotypes = vec!["p1".to_string(), "p2".to_string()];

    let manifest = compute_skip_manifest(
        WriteMode::AppendSkipExisting,
        &filter,
        &sample_sets,
        &chromosomes,
        &phenotypes,
    )
    .expect("partial coverage should return Some");

    // The same filter still answers conflict enumeration after the
    // manifest borrow — the API shape that removes the per-consumer clone.
    let conflicts = filter.existing_work(&sample_sets, &chromosomes, &phenotypes);
    assert_eq!(
        conflicts,
        vec!["sample_set_id=EUR/chrom=1/phenotype_id=p1".to_string()]
    );

    let mut remaining_keys = Vec::new();
    for (sample_set, chroms) in &manifest {
        for (chrom, phenos) in chroms {
            for pheno in phenos {
                remaining_keys.push(filter.build_partition_key(sample_set, chrom, pheno));
            }
        }
    }
    assert_eq!(
        conflicts.len() + remaining_keys.len(),
        sample_sets.len() * chromosomes.len() * phenotypes.len(),
        "conflicts and manifest work must tile the planned cross product"
    );
    for key in &conflicts {
        assert!(
            !remaining_keys.contains(key),
            "{key} is both a conflict and remaining work"
        );
    }
}

#[test]
fn test_compute_skip_manifest_returns_none_for_non_skip_modes() {
    use empiroar_storage::{compute_skip_manifest, WriteMode};

    let filter = create_test_filter(
        &["sample_set_id=EUR/chrom=1/phenotype_id=p1"],
        &["sample_set_id", "chrom", "phenotype_id"],
    );
    let sample_sets = vec!["EUR".to_string()];
    let chromosomes = vec!["1".to_string()];
    let phenotypes = vec!["p1".to_string()];

    for mode in [WriteMode::ErrorIfExists, WriteMode::Overwrite] {
        let result = compute_skip_manifest(mode, &filter, &sample_sets, &chromosomes, &phenotypes);
        assert!(
            result.is_none(),
            "expected None for {:?}, got {:?}",
            mode,
            result
        );
    }
}

#[test]
fn test_compute_skip_manifest_returns_none_when_no_existing_partitions() {
    use empiroar_storage::{compute_skip_manifest, WriteMode};

    // A scan that found nothing is a real answer, but there is nothing to
    // skip, so the manifest decision is still "run normally".
    let filter = create_test_filter(&[], &["sample_set_id", "chrom", "phenotype_id"]);

    let result = compute_skip_manifest(
        WriteMode::AppendSkipExisting,
        &filter,
        &["EUR".to_string()],
        &["1".to_string()],
        &["p1".to_string()],
    );
    assert!(result.is_none());
}

#[test]
fn test_compute_skip_manifest_empty_when_all_triplets_exist() {
    use empiroar_storage::{compute_skip_manifest, WriteMode};

    let filter = create_test_filter(
        &[
            "sample_set_id=EUR/chrom=1/phenotype_id=p1",
            "sample_set_id=EUR/chrom=1/phenotype_id=p2",
        ],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let manifest = compute_skip_manifest(
        WriteMode::AppendSkipExisting,
        &filter,
        &["EUR".to_string()],
        &["1".to_string()],
        &["p1".to_string(), "p2".to_string()],
    )
    .expect("AppendSkipExisting with existing partitions should return Some");

    assert!(
        manifest.is_empty(),
        "expected empty manifest for fully-cached run, got {:?}",
        manifest
    );
}

#[test]
fn test_compute_skip_manifest_partial_returns_remaining_work() {
    use empiroar_storage::{compute_skip_manifest, WriteMode};

    let filter = create_test_filter(
        &["sample_set_id=EUR/chrom=1/phenotype_id=p1"],
        &["sample_set_id", "chrom", "phenotype_id"],
    );

    let manifest = compute_skip_manifest(
        WriteMode::AppendSkipExisting,
        &filter,
        &["EUR".to_string(), "AFR".to_string()],
        &["1".to_string(), "2".to_string()],
        &["p1".to_string(), "p2".to_string()],
    )
    .expect("partial coverage should return Some");

    let eur = manifest.get("EUR").expect("EUR has remaining work");
    assert!(
        !eur.contains_key("1")
            || eur
                .get("1")
                .is_some_and(|ps| !ps.contains(&"p1".to_string())),
        "EUR/1/p1 already exists; manifest must not include it"
    );

    let afr = manifest.get("AFR").expect("AFR has all work remaining");
    assert!(afr.contains_key("1"));
    assert!(afr.contains_key("2"));
}
