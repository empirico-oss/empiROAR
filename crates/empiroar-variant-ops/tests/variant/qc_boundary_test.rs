//! Boundary and oracle tests for `variant_qc`: the orientation-aware metric
//! path, HWE chi² cutoffs, and result-set accessors.
//!
//! The `is_*` predicates use **strict** comparison (`maf < 0.05`). MAC/MAF
//! admission lives on `VariantQcThresholds::admits`. MAF/MAC and HWE values
//! are hand-computed from known counts.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{
    AltCodedGenotype, DatasetGenotypeCoding, VariantOrientation,
};
use empiroar_identity::sample_utils::SampleSet;
use empiroar_variant_ops::variant_qc::{
    calculate_batch_variant_qc_metrics, calculate_variant_qc_metrics, SampleIdOptions,
    SampleIdOptionsRef, VariantQC, VariantQCConfig, VariantQCMetrics, VariantQCResults,
};
use proptest::prelude::*;

const N: u32 = 10;

fn calculate_standard_qc_metrics(
    genotype: &ETXRoaringGenotype,
    sample_set: &SampleSet,
    hwe_enabled: bool,
) -> VariantQCMetrics {
    let decoded = DatasetGenotypeCoding::STANDARD
        .into_alt_coded_for_analysis(genotype.clone(), sample_set.sample_count() as u32)
        .expect("standard ALT-coded test genotype");
    calculate_variant_qc_metrics(&decoded, sample_set, hwe_enabled)
}

fn calculate_decoded_variant_qc_metrics(
    genotype: &ETXRoaringGenotype,
    sample_set: &SampleSet,
    encoded_allele_is_alt: bool,
    hwe_enabled: bool,
    minor_allele_encoded: bool,
    master_n_samples: u32,
) -> VariantQCMetrics {
    let mut raw = genotype.clone();
    VariantOrientation::from_parquet_columns(encoded_allele_is_alt, genotype.encoded_allele_flip())
        .apply_to_genotype(&mut raw);
    let decoded = DatasetGenotypeCoding::from_metadata(minor_allele_encoded)
        .into_alt_coded_for_analysis(raw, master_n_samples)
        .expect("valid oriented test genotype");
    calculate_variant_qc_metrics(&decoded, sample_set, hwe_enabled)
}

/// Build a QC metric row with explicit counts; all list fields empty.
fn metric(maf: f64, n_missing: u32, n_not_missing: u32, hwe: Option<f64>) -> VariantQCMetrics {
    VariantQCMetrics {
        sample_set_id: "ss".into(),
        variant_id: "v".into(),
        chrom: String::new(),
        n_het: 0,
        n_hom_alt: 0,
        n_hom_ref: 0,
        n_missing,
        n_not_missing,
        ac: 0,
        aaf: maf,
        maf,
        mac: 0,
        hwe_pvalue: hwe,
        het_sample_ids: None,
        hom_alt_sample_ids: None,
        missing_sample_ids: None,
        hom_ref_sample_ids: None,
    }
}

#[test]
fn is_rare_at_boundary_is_false() {
    // is_rare is `maf < 0.05`; exactly 0.05 must be false.
    assert!(!metric(0.05, 0, 10, None).is_rare());
    assert!(metric(0.0499, 0, 10, None).is_rare());
}

#[test]
fn missingness_rate_zero_total_returns_zero() {
    // Guard: n_missing + n_not_missing == 0 -> 0.0 (no divide-by-zero).
    assert_eq!(metric(0.0, 0, 0, None).missingness_rate(), 0.0);
}

#[test]
fn missingness_rate_exact_fraction() {
    // 3 missing of 12 total -> 0.25.
    assert!((metric(0.0, 3, 9, None).missingness_rate() - 0.25).abs() < 1e-12);
}

/// Provisional-PLINK oriented genotype (encoded_allele_is_alt=true, flip=false)
/// with `hets` het carriers and `alts` alt-hom carriers at low indices.
fn oriented_genotype(
    hets: &[u32],
    alts: &[u32],
    orientation: VariantOrientation,
) -> ETXRoaringGenotype {
    let mut het_bm = croaring::Bitmap::new();
    for &i in hets {
        het_bm.add(i);
    }
    let mut alt_bm = croaring::Bitmap::new();
    for &i in alts {
        alt_bm.add(i);
    }
    ETXRoaringGenotype::from_bitmaps(
        "chr1:100:A:T".into(),
        het_bm,
        alt_bm,
        croaring::Bitmap::new(),
        orientation,
    )
}

#[test]
fn orientation_aware_alt_encoded_matches_naive_counts() {
    // hets={0,1}, alt_homs={2}, N=10, encoded_allele_is_alt=true:
    // n_het=2, n_hom_alt=1, n_hom_ref=7; ac=2+2*1=4; aaf=4/20=0.2; maf=0.2; mac=4.
    let g = oriented_genotype(&[0, 1], &[2], VariantOrientation::PROVISIONAL_PLINK);
    let ss = SampleSet::all_samples(N, "ss".into());
    let m = calculate_decoded_variant_qc_metrics(&g, &ss, true, false, false, N);
    assert_eq!(m.n_het, 2);
    assert_eq!(m.n_hom_alt, 1);
    assert_eq!(m.n_hom_ref, 7);
    assert_eq!(m.ac, 4);
    assert!((m.aaf - 0.2).abs() < 1e-12);
    assert!((m.maf - 0.2).abs() < 1e-12);
    assert_eq!(m.mac, 4);
}

#[test]
fn orientation_aware_ref_encoded_swaps_hom_counts() {
    // Same carriers but encoded_allele_is_alt=false: A1 is REF, so hom-alt/hom-ref
    // swap -> n_hom_alt=7, n_hom_ref=1; ac=2+2*7=16; aaf=16/20=0.8; maf=0.2; mac=20-16=4.
    let g = oriented_genotype(&[0, 1], &[2], VariantOrientation::PROVISIONAL_PLINK);
    let ss = SampleSet::all_samples(N, "ss".into());
    let m = calculate_decoded_variant_qc_metrics(&g, &ss, false, false, false, N);
    assert_eq!(m.n_het, 2);
    assert_eq!(m.n_hom_alt, 7);
    assert_eq!(m.n_hom_ref, 1);
    assert_eq!(m.ac, 16);
    assert!((m.aaf - 0.8).abs() < 1e-12);
    assert!((m.maf - 0.2).abs() < 1e-12);
    assert_eq!(m.mac, 4);
}

#[test]
fn orientation_aware_minor_encoded_no_flip_matches_alt_encoded() {
    // minor_allele_encoded=true with flip=false and encoded_allele_is_alt=true:
    // the decode is identity, so counts equal the alt-encoded case.
    let g = oriented_genotype(&[0, 1], &[2], VariantOrientation::PROVISIONAL_PLINK);
    let ss = SampleSet::all_samples(N, "ss".into());
    let m = calculate_decoded_variant_qc_metrics(&g, &ss, true, false, true, N);
    assert_eq!(m.n_het, 2);
    assert_eq!(m.n_hom_alt, 1);
    assert_eq!(m.n_hom_ref, 7);
    assert_eq!(m.ac, 4);
    assert!((m.maf - 0.2).abs() < 1e-12);
}

#[test]
fn minor_encoded_false_false_qc_uses_same_alt_bitmap_for_count_and_ids() {
    let raw = oriented_genotype(
        &[1],
        &[0],
        VariantOrientation::from_parquet_columns(false, false),
    );
    let decoded: AltCodedGenotype = DatasetGenotypeCoding::from_metadata(true)
        .into_alt_coded_for_analysis(raw, N)
        .expect("valid Tier-A row");
    let sample_set = SampleSet::all_samples(N, "ss".into());
    let all_sample_ids: Vec<String> = (0..N).map(|idx| format!("s{idx}")).collect();
    let options = SampleIdOptionsRef {
        all_sample_ids: &all_sample_ids,
        include_missing: false,
        include_ref: false,
    };

    let metrics = calculate_batch_variant_qc_metrics(&[decoded], &sample_set, false, Some(options));

    assert_eq!(metrics[0].n_hom_alt, 1);
    assert_eq!(
        metrics[0].hom_alt_sample_ids.as_deref(),
        Some(&["s0".to_string()][..])
    );
}

#[test]
fn hwe_perfect_equilibrium_pvalue_high() {
    // Counts that sit exactly on HWE: N=100, p=0.5 -> 25 hom_ref, 50 het, 25 hom_alt.
    let mut g = ETXRoaringGenotype::new("v".into());
    for i in 0..50 {
        g.hets.add(i);
    }
    for i in 50..75 {
        g.encoded_homs.add(i);
    }
    // remaining 25 (75..100) are hom_ref (unset).
    let ss = SampleSet::all_samples(100, "ss".into());
    let m = calculate_standard_qc_metrics(&g, &ss, true);
    let p = m.hwe_pvalue.expect("HWE enabled");
    // The exact mid-p test at the mode is high but not 1.0: even a
    // perfectly-in-equilibrium count carries the observed outcome at half
    // weight. Hail's LeveneHaldane.exactMidP gives 0.9207086373 here.
    assert!(
        (p - 0.920_708_637_3).abs() < 1e-6,
        "perfect HWE mid-p must be ~0.9207, got {p}"
    );
}

#[test]
fn hwe_monomorphic_returns_half() {
    // Monomorphic variant: the support is a single outcome, which the mid-p
    // exact test half-weights -> 0.5 (matching Hail's exactMidP).
    let g = ETXRoaringGenotype::new("v".into());
    let ss = SampleSet::all_samples(100, "ss".into());
    let m = calculate_standard_qc_metrics(&g, &ss, true);
    assert_eq!(m.hwe_pvalue, Some(0.5));
}

#[test]
fn hwe_strong_excess_heterozygosity_pvalue_tiny() {
    // All-het variant at large N: the exact mid-p is astronomically small
    // (~8.7e-60 for N=200) but strictly positive, not the old chi-square 0.0.
    let mut g = ETXRoaringGenotype::new("v".into());
    for i in 0..200 {
        g.hets.add(i);
    }
    let ss = SampleSet::all_samples(200, "ss".into());
    let m = calculate_standard_qc_metrics(&g, &ss, true);
    let p = m.hwe_pvalue.expect("HWE enabled");
    assert!(
        p > 0.0 && p < 1e-50,
        "expected a tiny positive mid-p, got {p}"
    );
}

/// Build a genotype with the requested (het, hom_alt) counts, remaining samples
/// hom-ref, and evaluate the HWE mid-p through the public QC path.
fn hwe_pvalue_for(n_hom_ref: u32, n_het: u32, n_hom_alt: u32) -> f64 {
    let n = n_hom_ref + n_het + n_hom_alt;
    let mut g = ETXRoaringGenotype::new("v".into());
    for i in 0..n_het {
        g.hets.add(i);
    }
    for i in n_het..(n_het + n_hom_alt) {
        g.encoded_homs.add(i);
    }
    let ss = SampleSet::all_samples(n, "ss".into());
    calculate_standard_qc_metrics(&g, &ss, true)
        .hwe_pvalue
        .expect("HWE enabled")
}

/// Independent oracle: the two-sided mid-p over the Levene-Haldane distribution,
/// computed by full enumeration with log-factorials (a different code path from
/// the mode-anchored recurrence under test). Small N only.
fn levene_haldane_midp_oracle(n_hom_ref: u32, n_het: u32, n_hom_alt: u32) -> f64 {
    let n = (n_hom_ref + n_het + n_hom_alt) as i64;
    if n == 0 {
        return 1.0;
    }
    let rare_hom = n_hom_ref.min(n_hom_alt) as i64;
    let n_a = n_het as i64 + 2 * rare_hom; // minor-allele count
    let n_b = 2 * n - n_a; // major-allele count
    if n_a < 2 {
        return 0.5;
    }
    let ln_fact = |k: i64| -> f64 {
        let mut s = 0.0;
        let mut i = 2i64;
        while i <= k {
            s += (i as f64).ln();
            i += 1;
        }
        s
    };
    let ln2 = std::f64::consts::LN_2;
    let ln_denom = ln_fact(2 * n) - (ln_fact(n_a) + ln_fact(n_b));
    let parity = n_a % 2;
    let mut probs: Vec<(i64, f64)> = Vec::new();
    let mut h = parity;
    while h <= n_a {
        let n_aa = (n_b - h) / 2; // major homozygotes
        let n_bb = (n_a - h) / 2; // minor homozygotes
        let ln_p =
            (h as f64) * ln2 + ln_fact(n) - (ln_fact(n_aa) + ln_fact(h) + ln_fact(n_bb)) - ln_denom;
        probs.push((h, ln_p.exp()));
        h += 2;
    }
    let p_obs = probs
        .iter()
        .find(|(hh, _)| *hh == n_het as i64)
        .map(|(_, p)| *p)
        .expect("observed het count in support");
    let mut mid = 0.0;
    for (_, p) in &probs {
        let eps = f64::MIN_POSITIVE + 1e-12 * p.max(p_obs);
        if (*p - p_obs).abs() <= eps {
            mid += 0.5 * p;
        } else if *p < p_obs {
            mid += p;
        }
    }
    mid
}

#[test]
fn hwe_exact_matches_levene_haldane_oracle() {
    // Cross-check the mode-anchored recurrence against a full-enumeration
    // log-factorial oracle across het-deficit, het-excess, equilibrium, and
    // asymmetric small cases.
    let cases = [
        (4u32, 2u32, 3u32), // het deficit, N=9 (Hail worked example)
        (7, 2, 1),          // rare, N=10
        (2, 6, 1),          // het excess, N=9
        (25, 50, 25),       // perfect equilibrium, N=100
        (60, 30, 10),       // common, mild
        (98, 2, 0),         // rare, no minor homozygotes
    ];
    for (hr, het, ha) in cases {
        let got = hwe_pvalue_for(hr, het, ha);
        let want = levene_haldane_midp_oracle(hr, het, ha);
        assert!(
            (got - want).abs() <= 1e-9 + 1e-9 * want.abs(),
            "HWE mid-p mismatch for {hr}/{het}/{ha}: got {got}, oracle {want}"
        );
    }
}

#[test]
fn hwe_worked_example_matches_hail() {
    // N=9, genotypes 4/2/3: Hail LeveneHaldane.exactMidP = 0.113122.
    let p = hwe_pvalue_for(4, 2, 3);
    assert!((p - 0.113_122).abs() < 1e-6, "got {p}");
}

#[test]
fn hwe_rare_biobank_scale_variant_is_finite_not_zero() {
    // Synthetic biobank-scale rare variant (made up, not from any real dataset):
    // 498792 hom-ref, 1200 het, 8 hom-alt (N=500000). At this MAF the expected
    // minor-homozygote cell is far below 5 and the Pearson chi-square blows up to
    // ~71.5, so the old approximation short-circuited to exactly 0. The mid-p
    // exact test instead returns a small finite value. Pinned against the same
    // mode-normalized Levene-Haldane recurrence Hail uses (exactMidP).
    let p = hwe_pvalue_for(498_792, 1_200, 8);
    assert!(
        (p - 5.720_840_204_7e-7).abs() < 5.720_840_204_7e-13,
        "expected mid-p ~5.72084e-7, got {p}"
    );
}

fn results_fixture() -> VariantQCResults {
    // Two variants across two sample sets = four rows.
    let rows = vec![
        metric_with_ids("v1", "ssA", 0.1),
        metric_with_ids("v1", "ssB", 0.2),
        metric_with_ids("v2", "ssA", 0.3),
        metric_with_ids("v2", "ssB", 0.4),
    ];
    VariantQCResults {
        metrics: rows,
        total_variants_processed: 2,
        processing_time_ms: 42,
    }
}

fn metric_with_ids(variant_id: &str, sample_set_id: &str, maf: f64) -> VariantQCMetrics {
    let mut m = metric(maf, 0, 10, None);
    m.variant_id = variant_id.into();
    m.sample_set_id = sample_set_id.into();
    m
}

#[test]
fn get_metrics_returns_exact_row() {
    let r = results_fixture();
    let m = r.get_metrics("v2", "ssA").expect("row present");
    assert!((m.maf - 0.3).abs() < 1e-12);
    assert!(r.get_metrics("v2", "ssZ").is_none());
}

#[test]
fn get_variant_metrics_returns_both_sample_sets() {
    let r = results_fixture();
    let v1 = r.get_variant_metrics("v1");
    assert_eq!(v1.len(), 2);
    assert!(v1.iter().all(|m| m.variant_id == "v1"));
}

#[test]
fn get_sample_set_metrics_returns_both_variants() {
    let r = results_fixture();
    let ssa = r.get_sample_set_metrics("ssA");
    assert_eq!(ssa.len(), 2);
    assert!(ssa.iter().all(|m| m.sample_set_id == "ssA"));
}

#[test]
fn summary_counts_distinct_variants_and_sample_sets() {
    let r = results_fixture();
    let s = r.summary();
    assert_eq!(s.total_variants, 2);
    assert_eq!(s.total_sample_sets, 2);
    assert_eq!(s.total_metrics, 4);
    assert_eq!(s.processing_time_ms, 42);
}

#[test]
fn config_default_has_expected_values() {
    let c = VariantQCConfig::default();
    assert!(c.num_threads.is_none());
    assert!(!c.hwe_enabled);
    assert_eq!(c.batch_size, 1000);
    assert!(c.sample_id_options.is_none());
}

#[test]
fn legacy_variant_qc_new_stores_fields() {
    let q = VariantQC::new(0.12, 0.03, 0.5);
    assert!((q.maf - 0.12).abs() < 1e-12);
    assert!((q.missingness - 0.03).abs() < 1e-12);
    assert!((q.hwe_pvalue - 0.5).abs() < 1e-12);
}

#[test]
fn sample_id_options_as_ref_borrows_fields() {
    let opts = SampleIdOptions {
        all_sample_ids: vec!["s0".into(), "s1".into()],
        include_missing: true,
        include_ref: false,
    };
    let r = opts.as_ref();
    assert_eq!(r.all_sample_ids.len(), 2);
    assert!(r.include_missing);
    assert!(!r.include_ref);
}

proptest! {
    /// MAF/MAC derivation invariants over random het/alt carrier counts.
    #[test]
    fn maf_mac_derivation_invariants(
        n_het in 0u32..=N,
        n_alt in 0u32..=N,
    ) {
        prop_assume!(n_het + n_alt <= N);
        let hets: Vec<u32> = (0..n_het).collect();
        let alts: Vec<u32> = (n_het..n_het + n_alt).collect();
        let g = oriented_genotype(&hets, &alts, VariantOrientation::PROVISIONAL_PLINK);
        let ss = SampleSet::all_samples(N, "ss".into());
        let m = calculate_standard_qc_metrics(&g, &ss, false);

        // maf is folded into [0, 0.5].
        prop_assert!((0.0..=0.5).contains(&m.maf));
        // maf == min(aaf, 1-aaf).
        let folded = m.aaf.min(1.0 - m.aaf);
        prop_assert!((m.maf - folded).abs() < 1e-12);
        // mac == min(ac, 2*n_not_missing - ac).
        let expected_mac = m.ac.min(2 * m.n_not_missing - m.ac);
        prop_assert_eq!(m.mac, expected_mac);
    }

    /// missingness_rate is in [0,1] and monotone non-decreasing in n_missing.
    #[test]
    fn missingness_rate_monotone_in_missing(
        n_missing in 0u32..50,
        extra in 0u32..50,
        n_not_missing in 1u32..50,
    ) {
        let lo = metric(0.0, n_missing, n_not_missing, None).missingness_rate();
        let hi = metric(0.0, n_missing + extra, n_not_missing, None).missingness_rate();
        prop_assert!((0.0..=1.0).contains(&lo));
        prop_assert!((0.0..=1.0).contains(&hi));
        prop_assert!(hi >= lo - 1e-12, "raising n_missing must not lower the rate");
    }
}
