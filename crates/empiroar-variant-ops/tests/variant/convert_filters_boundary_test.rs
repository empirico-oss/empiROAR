//! Boundary tests for [`ConvertVariantFilter`] (PLINK-convert variant filter).
//!
//! `passes_filter` uses **strict** comparison operators for every threshold
//! (`mac < min_mac`, `mac > max_mac`, `maf < min_maf`, `maf > max_maf`,
//! `missingness_rate > max_missingness`, `hwe_pvalue < min_hwe`). These tests
//! pin each reject side AND the exact-boundary equality (value == threshold must
//! PASS), computing MAC/MAF/missingness from known carrier counts so the oracle
//! is exact rather than a range check.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::variant_row_filter::VariantRowFilter;
use empiroar_variant_ops::convert_filters::{qc_thresholds, ConvertVariantFilter};
use proptest::prelude::*;

/// Ten samples so MAC/MAF land on clean fractions.
const N: usize = 10;

fn sample_ids(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("s{i}")).collect()
}

/// Genotype with `hets` het carriers and `alt_homs` alt-hom carriers at the
/// lowest indices, plus `missing` missing carriers at the highest indices (so
/// carrier sets never overlap). For N=10 samples.
fn genotype(hets: &[u32], alt_homs: &[u32], missing: &[u32]) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new("chr1:100:A:T".to_string());
    for &i in hets {
        g.hets.add(i);
    }
    for &i in alt_homs {
        g.encoded_homs.add(i);
    }
    for &i in missing {
        g.missings.add(i);
    }
    g
}

/// Filter builder pinning one threshold at a time; all others `None`.
#[allow(clippy::too_many_arguments)]
fn filter(
    min_mac: Option<u32>,
    max_mac: Option<u32>,
    min_maf: Option<f64>,
    max_maf: Option<f64>,
    max_missingness: Option<f64>,
    min_hwe_pvalue: Option<f64>,
) -> ConvertVariantFilter {
    ConvertVariantFilter::new_with_variant_ids(
        None,
        qc_thresholds(min_mac, max_mac, min_maf, max_maf, max_missingness),
        min_hwe_pvalue,
        None,
        &sample_ids(N),
    )
    .expect("filter creation should succeed")
    .expect("filter should be active")
}

// hets={0,1}, alt_homs={2}: n_het=2, n_hom_alt=1, ac=2+2*1=4, n_not_missing=10,
// aaf=4/20=0.2, maf=0.2, mac=4 (aaf<0.5 so mac==ac).
fn maf_02_genotype() -> ETXRoaringGenotype {
    genotype(&[0, 1], &[2], &[])
}

#[test]
fn passes_filter_mac_at_min_boundary_passes() {
    // mac==4, min_mac==4: reject is `mac < min_mac` (4 < 4 false) -> pass.
    let (passes, stats) =
        filter(Some(4), None, None, None, None, None).passes_filter(&maf_02_genotype());
    assert!(passes);
    assert_eq!(stats.passed, 1);
    assert_eq!(stats.rejected_by_mac, 0);
}

#[test]
fn passes_filter_mac_below_min_rejected() {
    // mac==4, min_mac==5: 4 < 5 true -> reject.
    let (passes, stats) =
        filter(Some(5), None, None, None, None, None).passes_filter(&maf_02_genotype());
    assert!(!passes);
    assert_eq!(stats.rejected_by_mac, 1);
}

#[test]
fn passes_filter_mac_at_max_boundary_passes() {
    // mac==4, max_mac==4: reject is `mac > max_mac` (4 > 4 false) -> pass.
    let (passes, _) =
        filter(None, Some(4), None, None, None, None).passes_filter(&maf_02_genotype());
    assert!(passes);
}

#[test]
fn passes_filter_mac_above_max_rejected() {
    // mac==4, max_mac==3: 4 > 3 true -> reject.
    let (passes, stats) =
        filter(None, Some(3), None, None, None, None).passes_filter(&maf_02_genotype());
    assert!(!passes);
    assert_eq!(stats.rejected_by_mac, 1);
}

#[test]
fn passes_filter_maf_at_min_boundary_passes() {
    // maf==0.2, min_maf==0.2: reject is `maf < min_maf` (0.2 < 0.2 false) -> pass.
    let (passes, _) =
        filter(None, None, Some(0.2), None, None, None).passes_filter(&maf_02_genotype());
    assert!(passes);
}

#[test]
fn passes_filter_maf_below_min_rejected() {
    // maf==0.2, min_maf==0.25 -> reject.
    let (passes, stats) =
        filter(None, None, Some(0.25), None, None, None).passes_filter(&maf_02_genotype());
    assert!(!passes);
    assert_eq!(stats.rejected_by_maf, 1);
}

#[test]
fn passes_filter_maf_at_max_boundary_passes() {
    // maf==0.2, max_maf==0.2: reject is `maf > max_maf` (0.2 > 0.2 false) -> pass.
    let (passes, _) =
        filter(None, None, None, Some(0.2), None, None).passes_filter(&maf_02_genotype());
    assert!(passes);
}

#[test]
fn passes_filter_maf_above_max_rejected() {
    // maf==0.2, max_maf==0.15 -> reject.
    let (passes, stats) =
        filter(None, None, None, Some(0.15), None, None).passes_filter(&maf_02_genotype());
    assert!(!passes);
    assert_eq!(stats.rejected_by_maf, 1);
}

#[test]
fn passes_filter_missingness_at_boundary_passes() {
    // 1 missing of 10 -> missingness_rate == 0.1. max_missingness==0.1:
    // reject is `rate > max` (0.1 > 0.1 false) -> pass.
    // hets={0,1}, alt_homs={2} keep the variant polymorphic; missing={9}.
    let g = genotype(&[0, 1], &[2], &[9]);
    let (passes, _) = filter(None, None, None, None, Some(0.1), None).passes_filter(&g);
    assert!(passes);
}

#[test]
fn passes_filter_missingness_above_max_rejected() {
    // rate==0.1, max_missingness==0.09 -> reject.
    let g = genotype(&[0, 1], &[2], &[9]);
    let (passes, stats) = filter(None, None, None, None, Some(0.09), None).passes_filter(&g);
    assert!(!passes);
    assert_eq!(stats.rejected_by_missingness, 1);
}

#[test]
fn passes_filter_hwe_below_min_rejected() {
    // All-heterozygous variant: p=0.5, expected 2.5/5/2.5, observed 0/10/0
    // -> chi2 = 2.5 + 5 + 2.5 = 10, p = exp(-5) ~= 0.0067.
    let g = genotype(&(0..10).collect::<Vec<_>>(), &[], &[]);
    let (passes, stats) = filter(None, None, None, None, None, Some(0.05)).passes_filter(&g);
    assert!(!passes);
    assert_eq!(stats.rejected_by_hwe, 1);
}

#[test]
fn passes_filter_hwe_above_min_passes() {
    // Same variant (p ~= 0.0067) with a looser threshold below it -> pass.
    let g = genotype(&(0..10).collect::<Vec<_>>(), &[], &[]);
    let (passes, _) = filter(None, None, None, None, None, Some(0.001)).passes_filter(&g);
    assert!(passes);
}

#[test]
fn new_with_no_filters_returns_none() {
    let f = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, None, None, None, None),
        None,
        None,
        &sample_ids(N),
    )
    .expect("no-op filter construction should not error");
    assert!(f.is_none(), "no filters configured must yield None");
}

#[test]
fn new_variant_list_strips_comments_and_blanks_keeps_ids() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("variants.txt");
    std::fs::write(
        &path,
        "# header comment\n\nchr1:100:A:T\nchr1:200:C:G  # inline comment\n   \nchr2:5:T:A\n",
    )
    .unwrap();

    let f = ConvertVariantFilter::new(
        path.to_str(),
        qc_thresholds(None, None, None, None, None),
        None,
        None,
        &sample_ids(N),
    )
    .expect("filter creation should succeed")
    .expect("variant-list filter should be active");

    // Comment-only, blank, and whitespace lines dropped; inline comment stripped.
    assert!(f.variant_id_in_list("chr1:100:A:T"));
    assert!(f.variant_id_in_list("chr1:200:C:G"));
    assert!(f.variant_id_in_list("chr2:5:T:A"));
    assert!(!f.variant_id_in_list("chr9:9:A:T"));
    assert!(!f.variant_id_in_list("# header comment"));
}

#[test]
fn new_empty_variant_list_file_returns_err() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty.txt");
    std::fs::write(&path, "# only comments\n\n   \n").unwrap();

    let result = ConvertVariantFilter::new(
        path.to_str(),
        qc_thresholds(None, None, None, None, None),
        None,
        None,
        &sample_ids(N),
    );
    assert!(
        result.is_err(),
        "a variant-list file with no usable IDs must error"
    );
}

#[test]
fn variant_id_in_list_no_list_configured_always_true() {
    // MAC-only filter -> no variant list -> variant_id_in_list is unconditionally true.
    let f = filter(Some(1), None, None, None, None, None);
    assert!(f.variant_id_in_list("anything"));
    assert!(f.variant_id_in_list(""));
}

#[test]
fn get_filter_criteria_reflects_configured_thresholds() {
    let f = filter(
        Some(2),
        Some(50),
        Some(0.01),
        Some(0.4),
        Some(0.1),
        Some(1e-6),
    );
    let c = f.get_filter_criteria();
    assert_eq!(c.min_mac, Some(2));
    assert_eq!(c.max_mac, Some(50));
    assert_eq!(c.min_maf, Some(0.01));
    assert_eq!(c.max_maf, Some(0.4));
    assert_eq!(c.max_missingness, Some(0.1));
    assert_eq!(c.min_hwe_pvalue, Some(1e-6));
    // No variant list configured -> count is None.
    assert_eq!(c.variant_list_count, None);
}

#[test]
fn sample_set_id_no_sample_filter_is_all_samples() {
    let f = filter(Some(1), None, None, None, None, None);
    assert_eq!(f.sample_set_id(), "all_samples");
}

#[test]
fn variant_row_filter_trait_path_delegates_to_inherent_methods() {
    // Exercise the dyn VariantRowFilter dispatch (the 4 delegating methods).
    let f = filter(Some(5), None, None, None, None, None);
    let dyn_f: &dyn VariantRowFilter = &f;
    assert_eq!(dyn_f.sample_set_id(), "all_samples");
    assert!(dyn_f.variant_id_in_list("any"));
    let c = dyn_f.filter_criteria();
    assert_eq!(c.min_mac, Some(5));
    // mac==4 < min_mac==5 -> reject through the trait method.
    let (passes, _) = dyn_f.passes_filter(&maf_02_genotype());
    assert!(!passes);
}

proptest! {
    /// Monotonicity: a variant passing a tighter `min_maf` must pass every
    /// looser (smaller) `min_maf`. Drives random het/alt carrier counts.
    #[test]
    fn passes_filter_min_maf_monotone_tighter_implies_looser(
        n_het in 0u32..N as u32,
        n_alt in 0u32..N as u32,
        tight in 0.0f64..0.5,
        slack in 0.0f64..0.5,
    ) {
        // Keep carriers disjoint and within N.
        prop_assume!(n_het + n_alt <= N as u32);
        let hets: Vec<u32> = (0..n_het).collect();
        let alts: Vec<u32> = (n_het..n_het + n_alt).collect();
        let g = genotype(&hets, &alts, &[]);

        let looser = tight - slack; // <= tight
        let passes_tight = filter(None, None, Some(tight), None, None, None)
            .passes_filter(&g).0;
        let passes_loose = filter(None, None, Some(looser), None, None, None)
            .passes_filter(&g).0;
        if passes_tight {
            prop_assert!(passes_loose, "passing min_maf={tight} must imply passing {looser}");
        }
    }
}
